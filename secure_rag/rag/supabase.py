"""Opt-in Supabase demo. Local records and credentials are never copied automatically."""
import json
import os
from pathlib import Path
import re
from urllib.parse import urlencode, quote
from xml.etree import ElementTree as ET

PROJECT = Path(__file__).resolve().parents[2] / "datagrip"
CERT = PROJECT / "prod-ca-2021.crt"
PROFILE = PROJECT / ".connection.json"


def parameters(ref, host):
    if not re.fullmatch(r"[a-z0-9]{20}", ref):
        raise ValueError("Expected a 20-character project reference")
    if host == f"db.{ref}.supabase.co":
        user = "postgres"
    elif re.fullmatch(r"[a-z0-9-]+\.pooler\.supabase\.com", host):
        user = f"postgres.{ref}"
    else:
        raise ValueError("Use the matching direct database or Session pooler host from Connect")
    return dict(host=host, port=5432, user=user, dbname="postgres",
                sslmode="verify-full", sslrootcert=str(CERT))


def configure(ref, host):
    ref = ref.removeprefix("postgres.")
    params = parameters(ref, host)
    idea = PROJECT / ".idea"
    idea.mkdir(exist_ok=True)
    path = idea / "dataSources.xml"
    root = ET.Element("project", version="4")
    component = ET.SubElement(root, "component", name="DataSourceManagerImpl",
                              format="xml", **{"multifile-model": "true"})
    if path.exists():
        root = ET.parse(path).getroot()
        component = root.find("component[@name='DataSourceManagerImpl']")
        if component is None:
            raise ValueError("Unexpected DataGrip project configuration")
    identity = "d8a2227f-cd1f-409a-b08b-a71e2cfabf61"
    ds = component.find(f"data-source[@uuid='{identity}']")
    if ds is None:
        ds = ET.SubElement(component, "data-source", source="LOCAL",
                           name="Secure RAG • Supabase", uuid=identity)
    opts = urlencode({k: params[k] for k in ("user", "sslmode", "sslrootcert")}, quote_via=quote)
    url = f"jdbc:postgresql://{host}:5432/postgres?{opts}"
    for key, value in (("driver-ref", "postgresql"), ("synchronize", "true"),
                       ("jdbc-driver", "org.postgresql.Driver"), ("jdbc-url", url),
                       ("working-dir", "$ProjectFileDir$")):
        field = ds.find(key)
        if field is None:
            field = ET.SubElement(ds, key)
        field.text = value
    ET.indent(root)
    ET.ElementTree(root).write(path, encoding="UTF-8", xml_declaration=True)
    PROFILE.write_text(json.dumps(dict(ref=ref, host=host)) + "\n")
    return {"project": str(PROJECT), "user": params["user"], "host": host}


def initialize(db):
    for filename in ("01_schema.sql", "02_demo.sql"):
        db.execute((PROJECT / filename).read_text(encoding="utf-8"))
    return db.execute("SELECT source, extensions.vector_dims(embedding) "
                      "FROM secure_rag.incident_chunks ORDER BY source, part").fetchall()


def check(db):
    rows = db.execute("""
        SELECT source, part, extensions.vector_dims(embedding)
        FROM secure_rag.incident_chunks WHERE collection = 'demo'
        ORDER BY source, part
    """).fetchall()
    expected = [(name, 0, 1024) for name in ("INC-1042", "INC-2081", "MAIL-47", "OBS-72")]
    return {"demo_matches": rows == expected, "rows": len(rows),
            "dimensions": sorted({row[2] for row in rows})}


def connection_params():
    if not PROFILE.exists():
        raise ValueError("Run python main.py supabase configure first")
    if os.getenv("PGHOSTADDR") or os.getenv("PGSERVICE"):
        raise ValueError("Unset PGHOSTADDR and PGSERVICE before connecting")
    return parameters(**json.loads(PROFILE.read_text()))


def database_password():
    return os.environ.get("SUPABASE_DB_PASSWORD", "")


def connect(password=None, params=None):
    import psycopg

    password = password or database_password()
    if not password:
        raise ValueError("Set SUPABASE_DB_PASSWORD or supply a database password")
    return psycopg.connect(**(params or connection_params()), password=password,
                           connect_timeout=12, prepare_threshold=None)


def read_only(db):
    db.execute("SET TRANSACTION READ ONLY")
    db.execute("SET LOCAL search_path = pg_catalog, secure_rag, extensions")
