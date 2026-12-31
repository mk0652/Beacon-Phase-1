"""Secure, workflow-scoped external data connections for Beacon."""
from __future__ import annotations
import base64, hashlib, json
from fastapi import APIRouter, Body, Depends, HTTPException
from sqlalchemy import select
from cryptography.fernet import Fernet, InvalidToken
import pandas as pd
from . import auth, settings, workflow as W
from .db import DataConnection
router=APIRouter(prefix="/api/workflows/{wid}/connectors",tags=["data connectors"])
Wf,Usr,Db=Depends(auth.workflow),Depends(auth.user),Depends(auth.db)
PROVIDERS={"s3","snowflake","databricks"}
def _fernet():
    if len(settings.JWT_SECRET)<32: raise RuntimeError("Set a strong JWT_SECRET before storing connector credentials.")
    return Fernet(base64.urlsafe_b64encode(hashlib.sha256(("beacon-connector-v1:"+settings.JWT_SECRET).encode()).digest()))
def _seal(c): return _fernet().encrypt(json.dumps(c).encode())
def _open(r):
    try: return json.loads(_fernet().decrypt(r.config_ciphertext))
    except (InvalidToken,ValueError): raise HTTPException(500,"Could not decrypt credentials. Check whether JWT_SECRET changed.")
def _safe(r): return {"id":r.id,"provider":r.provider,"name":r.name,"created_at":r.created_at.isoformat()+"Z"}
def _row(cid,w,s):
    r=s.get(DataConnection,cid)
    if not r or r.workflow_id!=w.id: raise HTTPException(404,"Connection not found.")
    return r
def _connect(p,c):
    if p=="s3":
        import boto3
        return boto3.session.Session(aws_access_key_id=c.get("access_key_id") or None,aws_secret_access_key=c.get("secret_access_key") or None,aws_session_token=c.get("session_token") or None,region_name=c["region"]).client("s3")
    if p=="snowflake":
        import snowflake.connector
        return snowflake.connector.connect(account=c["account"],user=c["user"],password=c["password"],warehouse=c["warehouse"],database=c["database"],schema=c["schema"],role=c.get("role") or None,login_timeout=20,network_timeout=30)
    if p=="databricks":
        from databricks import sql
        return sql.connect(server_hostname=c["server_hostname"],http_path=c["http_path"],access_token=c["access_token"],_socket_timeout=30)
    raise HTTPException(400,"Unsupported data source.")
def _test(p,c):
    x=_connect(p,c)
    try:
        if p=="s3": x.list_buckets()
        else:
            cur=x.cursor()
            try: cur.execute("SELECT CURRENT_VERSION()" if p=="databricks" else "SELECT CURRENT_WAREHOUSE()"); cur.fetchone()
            finally: cur.close()
        return {"ok":True,"message":"Connection successful."}
    finally: x.close()
@router.get("")
def list_connections(w=Wf,s=Db):
    return [_safe(r) for r in s.scalars(select(DataConnection).where(DataConnection.workflow_id==w.id).order_by(DataConnection.created_at.desc()))]
@router.post("")
def create_connection(payload:dict=Body(),w=Wf,u=Usr,s=Db):
    p=str(payload.get("provider") or "").lower(); name=str(payload.get("name") or "").strip()[:160]; c=payload.get("config") or {}
    if p not in PROVIDERS or not name or not isinstance(c,dict): raise HTTPException(422,"Choose a supported source and name the connection.")
    try: result=_test(p,c)
    except Exception as e: raise HTTPException(400,f"Connection test failed: {str(e)[:400]}")
    r=DataConnection(workflow_id=w.id,provider=p,name=name,config_ciphertext=_seal(c),created_by=u.name); s.add(r); s.commit(); s.refresh(r)
    return {**_safe(r),"test":result}
@router.post("/{cid}/test")
def test_connection(cid:str,w=Wf,s=Db):
    r=_row(cid,w,s)
    try: return _test(r.provider,_open(r))
    except Exception as e: raise HTTPException(400,f"Connection test failed: {str(e)[:400]}")
@router.get("/{cid}/browse")
def browse(cid:str,path:str="",w=Wf,s=Db):
    r=_row(cid,w,s); c=_open(r); p=r.provider; x=_connect(p,c)
    try:
        if p=="s3":
            if not path: return {"kind":"buckets","items":[{"name":b["Name"],"type":"bucket"} for b in x.list_buckets().get("Buckets",[])]}
            bucket=path.split("/",1)[0]; prefix=path.split("/",1)[1] if "/" in path else ""
            z=x.list_objects_v2(Bucket=bucket,Prefix=prefix,Delimiter="/",MaxKeys=500)
            items=[{"name":v["Prefix"],"type":"folder"} for v in z.get("CommonPrefixes",[])]
            items += [{"name":v["Key"],"type":"file","size":v["Size"]} for v in z.get("Contents",[]) if not v["Key"].endswith("/")]
            return {"kind":"objects","bucket":bucket,"items":items}
        cur=x.cursor()
        try:
            cur.execute("SHOW SCHEMAS" if p=="snowflake" else "SHOW CATALOGS")
            rows=cur.fetchall()
            return {"kind":"schemas" if p=="snowflake" else "catalogs","items":[{"name":str(v[1] if p=="snowflake" else v[0]),"type":"schema" if p=="snowflake" else "catalog"} for v in rows]}
        finally: cur.close()
    except Exception as e: raise HTTPException(400,f"Could not browse source: {str(e)[:400]}")
    finally: x.close()
@router.post("/{cid}/import")
def import_data(cid:str,payload:dict=Body(),w=Wf,u=Usr,s=Db):
    r=_row(cid,w,s); c=_open(r); p=r.provider; name=str(payload.get("name") or "external_data.csv")[:240]
    if p=="s3":
        bucket=str(payload.get("bucket") or ""); key=str(payload.get("key") or "")
        if not bucket or not key or not key.lower().endswith((".csv",".tsv",".xlsx",".xlsm")): raise HTTPException(422,"Choose a CSV, TSV or Excel object from S3.")
        x=_connect(p,c)
        try: raw=x.get_object(Bucket=bucket,Key=key)["Body"].read()
        finally: x.close()
    else:
        query=str(payload.get("query") or "").strip()
        if not query.lower().startswith("select ") or ";" in query or len(query)>12000: raise HTTPException(422,"Enter one read-only SELECT query.")
        x=_connect(p,c)
        try:
            cur=x.cursor()
            try:
                cur.execute(query); cols=[d[0] for d in cur.description]; rows=cur.fetchmany(1000001)
                if len(rows)>1000000: raise HTTPException(413,"Query exceeds 1 million rows. Narrow it before importing.")
                frame=pd.DataFrame(rows,columns=cols)
            finally: cur.close()
        finally: x.close()
        import io
        out=io.StringIO(); frame.to_csv(out,index=False); raw=out.getvalue().encode()
        if not name.lower().endswith(".csv"): name+=".csv"
    try:
        added=[v.name for v in W.add_file(s,w,name,raw,u.name)]; s.commit(); return {"added":added}
    except Exception as e:
        s.rollback(); raise HTTPException(422,f"Beacon could not read selected data: {str(e)[:400]}")
@router.delete("/{cid}")
def delete_connection(cid:str,w=Wf,s=Db):
    r=_row(cid,w,s); s.delete(r); s.commit(); return {"deleted":True}
