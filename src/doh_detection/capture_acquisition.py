"""Bounded inbound download of a user-provided official dataset URL.

No contact form is submitted, no credentials are used, TLS stays verified.
An incomplete download is retained as .partial and never treated as a capture.
"""
from __future__ import annotations
import hashlib,json,shutil,ssl
from pathlib import Path
import urllib.request,urllib.parse
from .research_io import checked_output,write_json

class HTTPSRedirects(urllib.request.HTTPRedirectHandler):
    def redirect_request(self,request,fp,code,msg,headers,newurl):
        if urllib.parse.urlsplit(newurl).scheme!="https":
            raise ValueError("HTTPS-only download: insecure redirect refused")
        return super().redirect_request(request,fp,code,msg,headers,newurl)

def public_url(url):
    parsed=urllib.parse.urlsplit(url)
    return urllib.parse.urlunsplit((parsed.scheme,parsed.hostname or "",parsed.path,"",""))

def capture_kind(data):
    if data[:4] in {b"\xd4\xc3\xb2\xa1",b"\xa1\xb2\xc3\xd4",b"\x4d\x3c\xb2\xa1",b"\xa1\xb2\x3c\x4d"}:return "classic_pcap"
    if data[:4]==b"\x0a\x0d\x0d\x0a":return "pcapng"
    if data[:4] in {b"PK\x03\x04",b"PK\x05\x06"}:return "zip"
    if data[:2]==b"\x1f\x8b":return "gzip"
    return "unsupported"

def acquire(url,output,*,max_bytes=4*1024**3,reserve_bytes=5*1024**3,filename=None):
    output=checked_output(output,create=True)
    status={"complete":False,"ready_for_research":False,
            "max_bytes":int(max_bytes),"reserve_bytes":int(reserve_bytes),
            "note":"Download identity does not establish labels, client roles, independence or temporal readiness."}
    if not url:
        status.update(status="blocked",reason="Official CIC form must be completed by the user; a direct download URL is required.",
                      official_form="https://cicresearch.ca//CICDataset/DoHBrw-2020/")
        write_json(output/"acquisition.json",status);return status
    parsed=urllib.parse.urlsplit(url)
    if parsed.scheme!="https" or not parsed.hostname or parsed.username or parsed.password:
        raise ValueError("A credential-free HTTPS URL is required")
    if max_bytes<=0 or reserve_bytes<0:raise ValueError("Positive size limit and nonnegative disk reserve required")
    name=filename or Path(urllib.parse.unquote(parsed.path)).name or "dataset-download.bin"
    if name in {".",".."} or Path(name).name!=name or "\x00" in name:raise ValueError("Filename must be one safe basename")
    status["source_url_without_query"]=public_url(url)
    part=output/(name+".partial")
    try:
        if shutil.disk_usage(output).free<reserve_bytes+min(max_bytes,16*1024**2):
            raise ValueError("Insufficient free disk after required reserve")
        context=ssl.create_default_context()
        try:
            import certifi
            context=ssl.create_default_context(cafile=certifi.where())
        except ImportError:pass
        opener=urllib.request.build_opener(HTTPSRedirects(),urllib.request.HTTPSHandler(context=context))
        request=urllib.request.Request(url,headers={"User-Agent":"DoH-research-capture-intake/1"})
        with opener.open(request,timeout=30) as response:
            length=response.headers.get("Content-Length")
            if length is not None and int(length)>max_bytes:raise ValueError("Content-Length exceeds selected download budget")
            if "text/html" in response.headers.get("Content-Type","").lower():raise ValueError("Server returned an HTML form/login page, not a capture/archive")
            status["final_url_without_query"]=public_url(response.url)
            first=response.read(64*1024)
            kind=capture_kind(first)
            if kind=="unsupported":raise ValueError("Response has no supported PCAP/PCAPNG/ZIP/GZIP magic")
            size=0;digest=hashlib.sha256()
            with part.open("xb") as stream:
                block=first
                while block:
                    if size+len(block)>max_bytes:raise ValueError("Response exceeded selected download budget")
                    if shutil.disk_usage(output).free-len(block)<reserve_bytes:raise ValueError("Download stopped to preserve disk reserve")
                    stream.write(block);digest.update(block);size+=len(block)
                    block=response.read(1024*1024)
            if length is not None and size!=int(length):raise ValueError("Incomplete response body")
        target=output/name
        if target.exists():raise FileExistsError(target)
        part.rename(target)
        status.update(complete=True,status="downloaded",file=str(target),kind=kind,bytes=size,sha256=digest.hexdigest())
    except Exception as error:
        status.update(status="blocked_or_incomplete",error=f"{type(error).__name__}: {error}",
                      partial_retained=part.exists(),partial_bytes=part.stat().st_size if part.exists() else 0)
    write_json(output/"acquisition.json",status)
    return status
