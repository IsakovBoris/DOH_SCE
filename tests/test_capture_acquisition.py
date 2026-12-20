from pathlib import Path
import sys,tempfile,unittest
from unittest.mock import patch
sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/"src"))
from doh_detection.capture_acquisition import acquire,capture_kind,public_url,HTTPSRedirects
class AcquisitionTests(unittest.TestCase):
    def test_magic_and_no_html(self):
        self.assertEqual(capture_kind(b"\xd4\xc3\xb2\xa1abc"),"classic_pcap")
        self.assertEqual(capture_kind(b"\x0a\x0d\x0d\x0aabc"),"pcapng")
        self.assertEqual(capture_kind(b"PK\x03\x04abc"),"zip")
        self.assertEqual(capture_kind(b"<html>login"),"unsupported")
    def test_query_and_credentials_are_not_logged(self):
        self.assertEqual(public_url("https://example.org/file.zip?token=secret"),"https://example.org/file.zip")
    def test_missing_url_reports_blocked_without_network(self):
        with tempfile.TemporaryDirectory(dir=ROOT/".runtime/tmp") as temp:
            with patch("urllib.request.build_opener") as opener:
                result=acquire(None,Path(temp)/"out")
                self.assertFalse(result["complete"]);self.assertEqual(result["status"],"blocked")
                opener.assert_not_called()
    def test_unsafe_url_refused_before_network(self):
        for url in ["http://example.org/file.pcap","https://name:secret@example.org/file.pcap"]:
            with tempfile.TemporaryDirectory(dir=ROOT/".runtime/tmp") as temp,patch("urllib.request.build_opener") as opener:
                with self.assertRaises(ValueError):acquire(url,Path(temp)/"out")
                opener.assert_not_called()
    def test_downgrade_redirect_refused(self):
        with self.assertRaises(ValueError):HTTPSRedirects().redirect_request(None,None,302,"",{},"http://example.org/file.pcap")
if __name__=="__main__":unittest.main()
