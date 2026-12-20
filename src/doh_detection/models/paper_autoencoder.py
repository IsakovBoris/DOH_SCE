"""Optional TensorFlow model for paper-aligned controlled experiments.
Dense -> BatchNormalization -> activation for hidden layers is an explicit
implementation assumption. Artifacts restore inference, not optimizer state.
"""
from __future__ import annotations
import json,os
from pathlib import Path
import numpy as np

def configure_tensorflow():
    """Lazy optional import; require deterministic one-thread runtime."""
    for name in ('OMP_NUM_THREADS','TF_NUM_INTRAOP_THREADS','TF_NUM_INTEROP_THREADS'):
        os.environ.setdefault(name,'1')
    os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL','2')
    os.environ.setdefault('KERAS_HOME',str(Path(__file__).resolve().parents[3]/'.runtime/keras'))
    try:import tensorflow as tf
    except ImportError as error:raise ImportError('Install the optional TensorFlow replication environment') from error
    threading=tf.config.threading
    try:
        threading.set_intra_op_parallelism_threads(1);threading.set_inter_op_parallelism_threads(1)
    except RuntimeError as error:
        if threading.get_intra_op_parallelism_threads()!=1 or threading.get_inter_op_parallelism_threads()!=1:
            raise RuntimeError('TensorFlow initialized before its single-thread configuration') from error
    tf.config.experimental.enable_op_determinism()
    return tf

class TensorflowAutoencoder:
    """Dense MSE model; fit accepts only training and checkpoint-selection data.
    Alpha means Keras kernel L2, not sklearn sample-normalized alpha. Dense
    kernels use Glorot uniform, biases zero. Adam betas are .9 and .999.
    BN defaults are momentum=.99 and epsilon=.001, hidden layers only.
    """
    def __init__(self,*,hidden_layers=(62,9,62),batch_normalization=False,
                 activation='relu',output_activation='linear',learning_rate=.001,
                 batch_size=32,max_epochs=30,seed=42,checkpoint='last',patience=None,
                 min_delta=0.,alpha=0.,adam_epsilon=1e-7):
        self.hidden_layers=tuple(int(v) for v in hidden_layers)
        self.batch_normalization=bool(batch_normalization)
        self.activation=activation;self.output_activation=output_activation
        self.learning_rate=float(learning_rate);self.batch_size=int(batch_size)
        self.max_epochs=int(max_epochs);self.seed=int(seed);self.checkpoint=checkpoint
        self.patience=None if patience is None else int(patience)
        self.min_delta=float(min_delta);self.alpha=float(alpha);self.adam_epsilon=float(adam_epsilon)
        self.inference_batch_size_=4096
        if not self.hidden_layers or min(self.hidden_layers)<1:raise ValueError('Positive hidden-layer widths required')
        if activation not in {'relu','tanh'} or output_activation not in {'linear','sigmoid'}:raise ValueError('Unsupported activation')
        if checkpoint not in {'last','best'}:raise ValueError('checkpoint must be last or best')
        if self.batch_size<1 or self.max_epochs<1 or (self.patience is not None and self.patience<1):raise ValueError('Batch size, epochs and optional patience must be positive')
        if not np.isfinite([self.learning_rate,self.min_delta,self.alpha,self.adam_epsilon]).all() or self.learning_rate<=0 or self.adam_epsilon<=0 or self.min_delta<0 or self.alpha<0:raise ValueError('Invalid optimizer/stopping parameters')
        self.model_=None;self.input_dim_=None;self.training_history_=[];self.epochs_trained_=0
        self.best_epoch_=None;self.selected_epoch_=None;self.best_validation_mse_=None
        self.last_validation_mse_=None;self.selected_validation_mse_=None
    def get_config(self):
        return {n:getattr(self,n) for n in ('hidden_layers','batch_normalization','activation','output_activation','learning_rate','batch_size','max_epochs','seed','checkpoint','patience','min_delta','alpha','adam_epsilon')}
    def _build(self,dimension):
        tf=configure_tensorflow();tf.keras.backend.clear_session();tf.keras.utils.set_random_seed(self.seed)
        layers=[tf.keras.layers.Input(shape=(dimension,),dtype=tf.float32)]
        regularizer=tf.keras.regularizers.L2(self.alpha) if self.alpha else None
        for width in self.hidden_layers:
            layers.append(tf.keras.layers.Dense(width,activation=None,kernel_initializer='glorot_uniform',bias_initializer='zeros',kernel_regularizer=regularizer))
            if self.batch_normalization:layers.append(tf.keras.layers.BatchNormalization(momentum=.99,epsilon=.001))
            layers.append(tf.keras.layers.Activation(self.activation))
        layers.append(tf.keras.layers.Dense(dimension,activation=self.output_activation,kernel_initializer='glorot_uniform',bias_initializer='zeros',kernel_regularizer=regularizer))
        self.model_=tf.keras.Sequential(layers);self.input_dim_=int(dimension)
        return tf
    @staticmethod
    def _array(values,*,dimension=None,require_rows=False):
        result=np.asarray(values,dtype=np.float32)
        if result.ndim!=2 or result.shape[1]<1:raise ValueError('Inputs must be two-dimensional with a positive feature width')
        if dimension is not None and result.shape[1]!=dimension:raise ValueError('Input feature dimension differs from fitted model')
        if require_rows and not len(result):raise ValueError('Training and selection data must be nonempty')
        if not np.isfinite(result).all():raise ValueError('Inputs must be finite')
        return result
    def fit(self,train_x,selection_x):
        train=self._array(train_x,require_rows=True);selection=self._array(selection_x,dimension=train.shape[1],require_rows=True)
        tf=self._build(train.shape[1]);model=self.model_
        optimizer=tf.keras.optimizers.Adam(learning_rate=self.learning_rate,beta_1=.9,beta_2=.999,epsilon=self.adam_epsilon)
        @tf.function(input_signature=[tf.TensorSpec([None,train.shape[1]],tf.float32)])
        def train_batch(values):
            with tf.GradientTape() as tape:
                reconstruction=model(values,training=True)
                loss=tf.reduce_mean(tf.square(reconstruction-values))
                if model.losses:loss=loss+tf.add_n(model.losses)
            tf.debugging.assert_all_finite(loss,'Nonfinite training objective')
            gradients=tape.gradient(loss,model.trainable_variables)
            for gradient in gradients:tf.debugging.assert_all_finite(gradient,'Nonfinite gradient')
            optimizer.apply_gradients(zip(gradients,model.trainable_variables))
            return loss
        rng=np.random.default_rng(self.seed);self.training_history_=[];self.epochs_trained_=0
        best_loss=float('inf');progress_loss=float('inf');best_weights=None;stale=0
        for epoch in range(1,self.max_epochs+1):
            order=rng.permutation(len(train))
            for start in range(0,len(order),self.batch_size):train_batch(train[order[start:start+self.batch_size]])
            train_loss=float(np.mean(self.score_samples(train),dtype=np.float64))
            selection_loss=float(np.mean(self.score_samples(selection),dtype=np.float64))
            if not np.isfinite([train_loss,selection_loss]).all():raise ValueError('Nonfinite inference MSE')
            self.training_history_.append({'epoch':epoch,'train_mse':train_loss,'selection_validation_mse':selection_loss})
            self.epochs_trained_=epoch
            if selection_loss<best_loss:
                best_loss=selection_loss;self.best_epoch_=epoch
                best_weights=[np.array(v,copy=True) for v in model.get_weights()]
            if selection_loss<progress_loss-self.min_delta:progress_loss=selection_loss;stale=0
            else:stale+=1
            if self.patience is not None and stale>=self.patience:break
        if best_weights is None:raise RuntimeError('No finite checkpoint produced')
        self.best_validation_mse_=best_loss;self.last_validation_mse_=self.training_history_[-1]['selection_validation_mse']
        if self.checkpoint=='best':
            model.set_weights(best_weights);self.selected_epoch_=self.best_epoch_;self.selected_validation_mse_=best_loss
        else:self.selected_epoch_=self.epochs_trained_;self.selected_validation_mse_=self.last_validation_mse_
        return self
    def reconstruct(self,values):
        if self.model_ is None:raise RuntimeError('Fit or load the model before inference')
        data=self._array(values,dimension=self.input_dim_)
        if not len(data):return np.empty_like(data)
        chunks=[self.model_(data[start:start+self.inference_batch_size_],training=False).numpy() for start in range(0,len(data),self.inference_batch_size_)]
        result=np.concatenate(chunks,axis=0)
        if not np.isfinite(result).all():raise ValueError('Nonfinite reconstruction')
        return result
    def score_samples(self,values):
        data=self._array(values,dimension=self.input_dim_)
        residual=self.reconstruct(data).astype(np.float64)-data.astype(np.float64)
        return np.mean(residual*residual,axis=1)
    def save(self,path):
        if self.model_ is None or not self.epochs_trained_:raise RuntimeError('Fit before saving')
        path=Path(path);path.mkdir(parents=True,exist_ok=False)
        metadata={'format_version':1,'config':self.get_config(),'input_dim':self.input_dim_,
            'epochs_trained':self.epochs_trained_,'best_epoch':self.best_epoch_,'selected_epoch':self.selected_epoch_,
            'best_validation_mse':self.best_validation_mse_,'last_validation_mse':self.last_validation_mse_,
            'selected_validation_mse':self.selected_validation_mse_,'checkpoint_restoration':'inference only; optimizer not saved',
            'batch_normalization_order_assumption':'Dense -> BN -> activation; hidden layers only',
            'tensorflow_version':configure_tensorflow().__version__,'regularization_semantics':'Keras kernel L2; not sklearn alpha'}
        (path/'config.json').write_text(json.dumps(metadata,indent=2,allow_nan=False)+'\n',encoding='utf-8')
        (path/'history.json').write_text(json.dumps(self.training_history_,indent=2,allow_nan=False)+'\n',encoding='utf-8')
        weights={f'w{i:04d}':v for i,v in enumerate(self.model_.get_weights())}
        if not all(np.isfinite(v).all() for v in weights.values()):raise ValueError('Cannot save nonfinite weights')
        np.savez_compressed(path/'weights.npz',**weights)
        return path
    @classmethod
    def load(cls,path):
        path=Path(path);metadata=json.loads((path/'config.json').read_text(encoding='utf-8'))
        if metadata.get('format_version')!=1:raise ValueError('Unsupported artifact format')
        instance=cls(**metadata['config']);instance._build(int(metadata['input_dim']));expected=instance.model_.get_weights()
        with np.load(path/'weights.npz',allow_pickle=False) as archive:
            keys=[f'w{i:04d}' for i in range(len(expected))]
            if sorted(archive.files)!=keys:raise ValueError('Saved weight keys do not match architecture')
            weights=[archive[key] for key in keys]
            if any(v.shape!=r.shape or not np.isfinite(v).all() for v,r in zip(weights,expected)):raise ValueError('Invalid saved weight shapes or values')
            instance.model_.set_weights(weights)
        instance.training_history_=json.loads((path/'history.json').read_text(encoding='utf-8'))
        for name in ('epochs_trained','best_epoch','selected_epoch','best_validation_mse','last_validation_mse','selected_validation_mse'):
            setattr(instance,name+'_',metadata[name])
        return instance
