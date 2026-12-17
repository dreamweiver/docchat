"""Tests for document lifecycle (sweep + delete) using a fake DB connection.

No live Postgres needed — we assert the correct SQL/params are issued and that
return values reflect the reported rowcount.
"""

from contextlib import contextmanager

from app import documents as docs_mod


class _FakeCursor:
    def __init__(self, rowcount):
        self.rowcount = rowcount
        self.executed = []

    def execute(self, sql, params=None):
        self.executed.append((sql, params))

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


class _FakeConn:
    def __init__(self, rowcount):
        self.cursor_obj = _FakeCursor(rowcount)
        self.committed = False

    def cursor(self):
        return self.cursor_obj

    def commit(self):
        self.committed = True


def _patch_conn(monkeypatch, rowcount):
    conn = _FakeConn(rowcount)

    @contextmanager
    def fake_get_conn():
        yield conn

    monkeypatch.setattr(docs_mod, "get_conn", fake_get_conn)
    return conn


def test_sweep_expired_deletes_and_commits(monkeypatch):
    conn = _patch_conn(monkeypatch, rowcount=3)
    removed = docs_mod.sweep_expired()

    assert removed == 3
    assert conn.committed is True
    sql, params = conn.cursor_obj.executed[0]
    assert "DELETE FROM documents" in sql
    assert "created_at <" in sql  # time-based predicate, not a blanket delete


def test_delete_document_returns_true_when_removed(monkeypatch):
    conn = _patch_conn(monkeypatch, rowcount=1)
    assert docs_mod.delete_document("abc-123") is True
    sql, params = conn.cursor_obj.executed[0]
    assert sql.strip() == "DELETE FROM documents WHERE id = %s"
    assert params == ("abc-123",)


def test_delete_document_returns_false_when_absent(monkeypatch):
    _patch_conn(monkeypatch, rowcount=0)
    assert docs_mod.delete_document("missing") is False


class _FakeCursorFetch(_FakeCursor):
    def __init__(self, fetch_result):
        super().__init__(rowcount=0)
        self._fetch_result = fetch_result

    def fetchone(self):
        return self._fetch_result


def _patch_conn_fetch(monkeypatch, fetch_result):
    conn = _FakeConn(0)
    conn.cursor_obj = _FakeCursorFetch(fetch_result)

    @contextmanager
    def fake_get_conn():
        yield conn

    monkeypatch.setattr(docs_mod, "get_conn", fake_get_conn)
    return conn


def test_document_exists_true_when_row_found(monkeypatch):
    _patch_conn_fetch(monkeypatch, fetch_result=(1,))
    assert docs_mod.document_exists("abc-123") is True


def test_document_exists_false_when_absent(monkeypatch):
    _patch_conn_fetch(monkeypatch, fetch_result=None)
    assert docs_mod.document_exists("nope") is False
