import importlib.util
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from urllib.parse import parse_qs, urlsplit
from xml.etree import ElementTree as ET

from secure_rag.rag import supabase

REF = "abcdefghijklmnopqrst"
HOST = "aws-0-us-east-1.pooler.supabase.com"


class SupabaseTests(unittest.TestCase):
    def test_direct_host_must_match_project(self):
        host = f"db.{REF}.supabase.co"
        params = supabase.parameters(REF, host)
        self.assertEqual(params["user"], "postgres")
        self.assertEqual(params["sslmode"], "verify-full")
        with self.assertRaises(ValueError):
            supabase.parameters("z" * 20, host)

    def test_demo_check(self):
        from unittest.mock import Mock
        db = Mock()
        rows = [(name, 0, 1024) for name in ("INC-1042", "INC-2081", "MAIL-47", "OBS-72")]
        db.execute.return_value.fetchall.return_value = rows
        self.assertTrue(supabase.check(db)["demo_matches"])
        rows[0] = ("INC-1042", 0, 512)
        self.assertFalse(supabase.check(db)["demo_matches"])
        rows.pop()
        self.assertFalse(supabase.check(db)["demo_matches"])

    def test_verified_session_endpoint(self):
        params = supabase.parameters(REF, HOST)
        self.assertEqual(params["user"], f"postgres.{REF}")
        self.assertEqual(params["port"], 5432)
        self.assertEqual(params["sslmode"], "verify-full")
        self.assertIn("BEGIN CERTIFICATE", Path(params["sslrootcert"]).read_text())
        for bad in ("example.com", "postgres://user@example.com", HOST + ".example.com",
                    HOST + ":6543", "127.0.0.1", "another," + HOST):
            with self.assertRaises(ValueError):
                supabase.parameters(REF, bad)
        with self.assertRaises(ValueError):
            supabase.parameters("postgres:" + REF, HOST)

    def test_datagrip_profile(self):
        with TemporaryDirectory() as tmp, patch.object(supabase, "PROJECT", Path(tmp)), \
                patch.object(supabase, "PROFILE", Path(tmp) / ".connection.json"):
            for _ in range(2):
                supabase.configure(REF, HOST)
            self.assertEqual(json.loads(supabase.PROFILE.read_text()), {"ref": REF, "host": HOST})
            tree = ET.parse(Path(tmp) / ".idea/dataSources.xml")
            sources = tree.findall(".//data-source")
            self.assertEqual(len(sources), 1)
            url = urlsplit(sources[0].findtext("jdbc-url").removeprefix("jdbc:"))
            self.assertEqual((url.hostname, url.port, url.path), (HOST, 5432, "/postgres"))
            options = parse_qs(url.query)
            self.assertEqual(options["user"], ["postgres." + REF])
            self.assertEqual(options["sslmode"], ["verify-full"])
            self.assertEqual(options["sslrootcert"], [str(supabase.CERT)])
            self.assertNotIn("password", options)

    def test_demo_is_synthetic(self):
        rows = (supabase.PROJECT / "02_demo.sql").read_text()
        self.assertNotIn("TEST-UNTRUSTED", rows)
        self.assertEqual(rows.count("::extensions.vector"), 4)
        for source in ("MAIL-47", "OBS-72", "INC-2081", "INC-1042"):
            self.assertIn(f"('demo', '{source}', 0,", rows)

    @unittest.skipUnless(importlib.util.find_spec("psycopg"), "requires psycopg")
    @patch.dict("os.environ", {"SUPABASE_DB_PASSWORD": "from-environment"})
    @patch("psycopg.connect")
    def test_password_environment_default(self, connect):
        params = supabase.parameters(REF, HOST)
        supabase.connect(params=params)
        self.assertEqual(connect.call_args.kwargs["password"], "from-environment")
        supabase.connect("explicit", params)
        self.assertEqual(connect.call_args.kwargs["password"], "explicit")
        self.assertNotIn("password", params)
