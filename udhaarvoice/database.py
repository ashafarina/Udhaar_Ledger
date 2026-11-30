"""Database repository abstraction and backends for UdhaarVoice.

Supports local SQLite (default for dev/demo) and persistent Postgres/Supabase
via secrets or environment variables. Every query is scoped by `shop_id`.
Transactions are strictly append-only.
"""

from __future__ import annotations

import csv
import hashlib
import hmac
import io
import os
import sqlite3
import threading
import uuid
import zipfile
from abc import ABC, abstractmethod
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Literal

IST = timezone(timedelta(hours=5, minutes=30))

TxnType = Literal["CREDIT", "PAYMENT", "REVERSAL"]
TxnSource = Literal["VOICE", "MANUAL"]


def now_ist_iso() -> str:
    """Return current timestamp in IST as an ISO-8601 string."""
    return datetime.now(IST).replace(microsecond=0).isoformat()


def hash_pin(pin: str, salt: bytes | None = None) -> str:
    """Hash a shop PIN using PBKDF2-HMAC-SHA256 with a random salt."""
    clean_pin = pin.strip()
    if not clean_pin:
        raise ValueError("PIN cannot be empty.")
    salt_bytes = salt if salt is not None else os.urandom(16)
    digest = hashlib.pbkdf2_hmac("sha256", clean_pin.encode("utf-8"), salt_bytes, 120_000)
    return f"pbkdf2_sha256${salt_bytes.hex()}${digest.hex()}"


def verify_pin(pin: str, stored_hash: str) -> bool:
    """Verify a shop PIN against a stored PBKDF2 hash in constant time."""
    if not pin or not stored_hash:
        return False
    parts = stored_hash.split("$")
    if len(parts) != 3 or parts[0] != "pbkdf2_sha256":
        return False
    try:
        salt_bytes = bytes.fromhex(parts[1])
        expected = bytes.fromhex(parts[2])
    except ValueError:
        return False
    actual = hashlib.pbkdf2_hmac("sha256", pin.strip().encode("utf-8"), salt_bytes, 120_000)
    return hmac.compare_digest(actual, expected)


class DatabaseError(Exception):
    """Base error for database operations."""


class DuplicateIdempotencyKeyError(DatabaseError):
    """Raised when inserting a transaction with an existing idempotency_key."""

    def __init__(self, idempotency_key: str, existing_txn: "Transaction | None" = None) -> None:
        self.idempotency_key = idempotency_key
        self.existing_txn = existing_txn
        super().__init__(f"Duplicate idempotency_key: {idempotency_key}")


@dataclass(frozen=True)
class Shop:
    id: str
    name: str
    pin_hash: str
    language: str
    created_at: str


@dataclass(frozen=True)
class Customer:
    id: str
    shop_id: str
    name: str
    name_normalized: str
    phone: str | None
    created_at: str


@dataclass(frozen=True)
class Transaction:
    id: str
    shop_id: str
    customer_id: str
    type: TxnType
    amount_paise: int
    description: str
    created_at: str
    reverses_txn_id: str | None
    idempotency_key: str
    source: TxnSource
    raw_transcript: str | None = None


class LedgerRepository(ABC):
    """Abstract storage interface for UdhaarVoice."""

    @property
    @abstractmethod
    def is_ephemeral(self) -> bool:
        """True if stored on ephemeral local filesystem/memory."""

    @property
    @abstractmethod
    def backend_name(self) -> str:
        """Human-readable backend identifier ('sqlite' or 'postgres')."""

    @abstractmethod
    def init_schema(self) -> None:
        """Create tables and indexes if they do not exist."""

    @abstractmethod
    def list_shops(self) -> list[Shop]:
        """Return all shops ordered by creation time."""

    @abstractmethod
    def get_shop(self, shop_id: str) -> Shop | None:
        """Return a shop by ID."""

    @abstractmethod
    def create_shop(
        self,
        name: str,
        pin_hash: str,
        language: str = "en",
        shop_id: str | None = None,
        created_at: str | None = None,
    ) -> Shop:
        """Create a new shop."""

    @abstractmethod
    def update_shop_settings(
        self,
        shop_id: str,
        name: str | None = None,
        pin_hash: str | None = None,
        language: str | None = None,
    ) -> Shop:
        """Update shop metadata (name, PIN hash, or default language)."""

    @abstractmethod
    def list_customers(self, shop_id: str) -> list[Customer]:
        """Return all customers belonging to `shop_id`."""

    @abstractmethod
    def get_customer(self, shop_id: str, customer_id: str) -> Customer | None:
        """Return a single customer scoped to `shop_id`."""

    @abstractmethod
    def create_customer(
        self,
        shop_id: str,
        name: str,
        name_normalized: str,
        phone: str | None = None,
        customer_id: str | None = None,
        created_at: str | None = None,
    ) -> Customer:
        """Create a customer under `shop_id`."""

    @abstractmethod
    def update_customer(
        self,
        shop_id: str,
        customer_id: str,
        name: str | None = None,
        name_normalized: str | None = None,
        phone: str | None = None,
    ) -> Customer:
        """Update customer contact details."""

    @abstractmethod
    def insert_transaction(self, txn: Transaction) -> Transaction:
        """Append a transaction row. Raises DuplicateIdempotencyKeyError on replay."""

    @abstractmethod
    def get_transaction(self, shop_id: str, txn_id: str) -> Transaction | None:
        """Return a single transaction scoped to `shop_id`."""

    @abstractmethod
    def get_transaction_by_idempotency_key(self, idempotency_key: str) -> Transaction | None:
        """Look up a transaction by its unique idempotency key."""

    @abstractmethod
    def list_transactions(
        self,
        shop_id: str,
        customer_id: str | None = None,
        txn_type: str | None = None,
        date_from: str | None = None,
        date_to: str | None = None,
    ) -> list[Transaction]:
        """List transactions for `shop_id`, ordered oldest-to-newest."""

    @abstractmethod
    def get_reversed_txn_ids(self, shop_id: str) -> set[str]:
        """Return IDs of transactions that have an associated REVERSAL entry."""

    @abstractmethod
    def export_csv_zip(self, shop_id: str) -> bytes:
        """Export shop, customers, and transactions as a ZIP of CSV files."""

    @abstractmethod
    def export_sqlite_bytes(self, shop_id: str | None = None) -> bytes:
        """Export a portable SQLite database snapshot as bytes."""

    @abstractmethod
    def restore_from_backup_zip(self, data: bytes) -> dict[str, int]:
        """Restore shops, customers, and transactions from a CSV ZIP backup."""

    @abstractmethod
    def restore_from_sqlite_bytes(self, data: bytes) -> dict[str, int]:
        """Restore data from a SQLite backup file."""


def _row_to_shop(row: tuple[Any, ...]) -> Shop:
    return Shop(id=row[0], name=row[1], pin_hash=row[2], language=row[3], created_at=row[4])


def _row_to_customer(row: tuple[Any, ...]) -> Customer:
    return Customer(
        id=row[0],
        shop_id=row[1],
        name=row[2],
        name_normalized=row[3],
        phone=row[4],
        created_at=row[5],
    )


def _row_to_transaction(row: tuple[Any, ...]) -> Transaction:
    return Transaction(
        id=row[0],
        shop_id=row[1],
        customer_id=row[2],
        type=row[3],
        amount_paise=int(row[4]),
        description=row[5] or "",
        created_at=row[6],
        reverses_txn_id=row[7],
        idempotency_key=row[8],
        source=row[9],
        raw_transcript=row[10],
    )


def _build_csv_zip_bytes(
    shops: list[Shop], customers: list[Customer], transactions: list[Transaction]
) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        s_io = io.StringIO()
        sw = csv.writer(s_io)
        sw.writerow(["id", "name", "pin_hash", "language", "created_at"])
        for s in shops:
            sw.writerow([s.id, s.name, s.pin_hash, s.language, s.created_at])
        zf.writestr("shops.csv", s_io.getvalue())

        c_io = io.StringIO()
        cw = csv.writer(c_io)
        cw.writerow(["id", "shop_id", "name", "name_normalized", "phone", "created_at"])
        for c in customers:
            cw.writerow([c.id, c.shop_id, c.name, c.name_normalized, c.phone or "", c.created_at])
        zf.writestr("customers.csv", c_io.getvalue())

        t_io = io.StringIO()
        tw = csv.writer(t_io)
        tw.writerow([
            "id",
            "shop_id",
            "customer_id",
            "type",
            "amount_paise",
            "description",
            "created_at",
            "reverses_txn_id",
            "idempotency_key",
            "source",
            "raw_transcript",
        ])
        for t in transactions:
            tw.writerow([
                t.id,
                t.shop_id,
                t.customer_id,
                t.type,
                t.amount_paise,
                t.description,
                t.created_at,
                t.reverses_txn_id or "",
                t.idempotency_key,
                t.source,
                t.raw_transcript or "",
            ])
        zf.writestr("transactions.csv", t_io.getvalue())
    return buf.getvalue()


def _parse_csv_zip_bytes(data: bytes) -> tuple[list[Shop], list[Customer], list[Transaction]]:
    try:
        zf = zipfile.ZipFile(io.BytesIO(data), "r")
    except zipfile.BadZipFile as exc:
        raise DatabaseError("Invalid backup ZIP file.") from exc

    with zf:
        names = set(zf.namelist())
        required = {"shops.csv", "customers.csv", "transactions.csv"}
        if not required.issubset(names):
            missing = ", ".join(sorted(required - names))
            raise DatabaseError(f"Backup ZIP missing required files: {missing}")

        shops: list[Shop] = []
        for row in csv.DictReader(io.StringIO(zf.read("shops.csv").decode("utf-8"))):
            shops.append(
                Shop(
                    id=row["id"],
                    name=row["name"],
                    pin_hash=row["pin_hash"],
                    language=row.get("language") or "en",
                    created_at=row["created_at"],
                )
            )

        customers: list[Customer] = []
        for row in csv.DictReader(io.StringIO(zf.read("customers.csv").decode("utf-8"))):
            customers.append(
                Customer(
                    id=row["id"],
                    shop_id=row["shop_id"],
                    name=row["name"],
                    name_normalized=row["name_normalized"],
                    phone=row["phone"] or None,
                    created_at=row["created_at"],
                )
            )

        transactions: list[Transaction] = []
        for row in csv.DictReader(io.StringIO(zf.read("transactions.csv").decode("utf-8"))):
            transactions.append(
                Transaction(
                    id=row["id"],
                    shop_id=row["shop_id"],
                    customer_id=row["customer_id"],
                    type=row["type"],  # type: ignore[arg-type]
                    amount_paise=int(row["amount_paise"]),
                    description=row.get("description") or "",
                    created_at=row["created_at"],
                    reverses_txn_id=row["reverses_txn_id"] or None,
                    idempotency_key=row["idempotency_key"],
                    source=row["source"],  # type: ignore[arg-type]
                    raw_transcript=row["raw_transcript"] or None,
                )
            )
    return shops, customers, transactions


class SQLiteRepository(LedgerRepository):
    """SQLite backend (local dev/demo or in-memory testing)."""

    def __init__(self, db_path: str | Path = "udhaarvoice.db") -> None:
        self._db_path = str(db_path)
        self._is_memory = self._db_path == ":memory:"
        self._lock = threading.RLock()
        self._shared_conn: sqlite3.Connection | None = None
        if self._is_memory:
            self._shared_conn = sqlite3.connect(":memory:", check_same_thread=False)
            self._shared_conn.execute("PRAGMA foreign_keys = ON")
        self.init_schema()

    @property
    def is_ephemeral(self) -> bool:
        return True

    @property
    def backend_name(self) -> str:
        return "sqlite"

    def _connect(self) -> sqlite3.Connection:
        if self._shared_conn is not None:
            return self._shared_conn
        conn = sqlite3.connect(self._db_path, check_same_thread=False)
        conn.execute("PRAGMA foreign_keys = ON")
        return conn

    def _close_if_needed(self, conn: sqlite3.Connection) -> None:
        if not self._is_memory:
            conn.close()

    def init_schema(self) -> None:
        with self._lock:
            conn = self._connect()
            try:
                with conn:
                    conn.executescript(
                        """
                        PRAGMA foreign_keys = ON;
                        CREATE TABLE IF NOT EXISTS shops (
                            id TEXT PRIMARY KEY,
                            name TEXT NOT NULL,
                            pin_hash TEXT NOT NULL,
                            language TEXT NOT NULL DEFAULT 'en',
                            created_at TEXT NOT NULL
                        );
                        CREATE TABLE IF NOT EXISTS customers (
                            id TEXT PRIMARY KEY,
                            shop_id TEXT NOT NULL REFERENCES shops(id),
                            name TEXT NOT NULL,
                            name_normalized TEXT NOT NULL,
                            phone TEXT,
                            created_at TEXT NOT NULL
                        );
                        CREATE TABLE IF NOT EXISTS transactions (
                            id TEXT PRIMARY KEY,
                            shop_id TEXT NOT NULL REFERENCES shops(id),
                            customer_id TEXT NOT NULL REFERENCES customers(id),
                            type TEXT NOT NULL CHECK (type IN ('CREDIT', 'PAYMENT', 'REVERSAL')),
                            amount_paise INTEGER NOT NULL CHECK (amount_paise > 0),
                            description TEXT NOT NULL DEFAULT '',
                            created_at TEXT NOT NULL,
                            reverses_txn_id TEXT REFERENCES transactions(id),
                            idempotency_key TEXT NOT NULL UNIQUE,
                            source TEXT NOT NULL CHECK (source IN ('VOICE', 'MANUAL')),
                            raw_transcript TEXT
                        );
                        CREATE INDEX IF NOT EXISTS idx_customers_shop ON customers(shop_id);
                        CREATE INDEX IF NOT EXISTS idx_customers_norm ON customers(shop_id, name_normalized);
                        CREATE INDEX IF NOT EXISTS idx_txns_shop_cust ON transactions(shop_id, customer_id, created_at);
                        CREATE INDEX IF NOT EXISTS idx_txns_reverses ON transactions(reverses_txn_id);

                        CREATE TRIGGER IF NOT EXISTS prevent_txn_update
                        BEFORE UPDATE ON transactions
                        BEGIN
                            SELECT RAISE(ABORT, 'Ledger is append-only: transactions cannot be updated');
                        END;

                        CREATE TRIGGER IF NOT EXISTS prevent_txn_delete
                        BEFORE DELETE ON transactions
                        BEGIN
                            SELECT RAISE(ABORT, 'Ledger is append-only: transactions cannot be deleted');
                        END;
                        """
                    )
            finally:
                self._close_if_needed(conn)

    def list_shops(self) -> list[Shop]:
        with self._lock:
            conn = self._connect()
            try:
                rows = conn.execute(
                    "SELECT id, name, pin_hash, language, created_at FROM shops ORDER BY created_at ASC"
                ).fetchall()
                return [_row_to_shop(r) for r in rows]
            finally:
                self._close_if_needed(conn)

    def get_shop(self, shop_id: str) -> Shop | None:
        with self._lock:
            conn = self._connect()
            try:
                row = conn.execute(
                    "SELECT id, name, pin_hash, language, created_at FROM shops WHERE id = ?",
                    (shop_id,),
                ).fetchone()
                return _row_to_shop(row) if row else None
            finally:
                self._close_if_needed(conn)

    def create_shop(
        self,
        name: str,
        pin_hash: str,
        language: str = "en",
        shop_id: str | None = None,
        created_at: str | None = None,
    ) -> Shop:
        shop = Shop(
            id=shop_id or f"shop_{uuid.uuid4().hex[:10]}",
            name=name.strip(),
            pin_hash=pin_hash,
            language=language or "en",
            created_at=created_at or now_ist_iso(),
        )
        with self._lock:
            conn = self._connect()
            try:
                with conn:
                    conn.execute(
                        "INSERT INTO shops (id, name, pin_hash, language, created_at) VALUES (?, ?, ?, ?, ?)",
                        (shop.id, shop.name, shop.pin_hash, shop.language, shop.created_at),
                    )
                return shop
            finally:
                self._close_if_needed(conn)

    def update_shop_settings(
        self,
        shop_id: str,
        name: str | None = None,
        pin_hash: str | None = None,
        language: str | None = None,
    ) -> Shop:
        with self._lock:
            existing = self.get_shop(shop_id)
            if not existing:
                raise DatabaseError(f"Shop not found: {shop_id}")
            new_name = name.strip() if name is not None else existing.name
            new_pin_hash = pin_hash if pin_hash is not None else existing.pin_hash
            new_lang = language if language is not None else existing.language
            conn = self._connect()
            try:
                with conn:
                    conn.execute(
                        "UPDATE shops SET name = ?, pin_hash = ?, language = ? WHERE id = ?",
                        (new_name, new_pin_hash, new_lang, shop_id),
                    )
                return Shop(
                    id=shop_id,
                    name=new_name,
                    pin_hash=new_pin_hash,
                    language=new_lang,
                    created_at=existing.created_at,
                )
            finally:
                self._close_if_needed(conn)

    def list_customers(self, shop_id: str) -> list[Customer]:
        with self._lock:
            conn = self._connect()
            try:
                rows = conn.execute(
                    """
                    SELECT id, shop_id, name, name_normalized, phone, created_at
                    FROM customers
                    WHERE shop_id = ?
                    ORDER BY name ASC
                    """,
                    (shop_id,),
                ).fetchall()
                return [_row_to_customer(r) for r in rows]
            finally:
                self._close_if_needed(conn)

    def get_customer(self, shop_id: str, customer_id: str) -> Customer | None:
        with self._lock:
            conn = self._connect()
            try:
                row = conn.execute(
                    """
                    SELECT id, shop_id, name, name_normalized, phone, created_at
                    FROM customers
                    WHERE shop_id = ? AND id = ?
                    """,
                    (shop_id, customer_id),
                ).fetchone()
                return _row_to_customer(row) if row else None
            finally:
                self._close_if_needed(conn)

    def create_customer(
        self,
        shop_id: str,
        name: str,
        name_normalized: str,
        phone: str | None = None,
        customer_id: str | None = None,
        created_at: str | None = None,
    ) -> Customer:
        cust = Customer(
            id=customer_id or f"cust_{uuid.uuid4().hex[:10]}",
            shop_id=shop_id,
            name=name.strip(),
            name_normalized=name_normalized.strip(),
            phone=phone.strip() if phone and phone.strip() else None,
            created_at=created_at or now_ist_iso(),
        )
        with self._lock:
            conn = self._connect()
            try:
                with conn:
                    conn.execute(
                        """
                        INSERT INTO customers (id, shop_id, name, name_normalized, phone, created_at)
                        VALUES (?, ?, ?, ?, ?, ?)
                        """,
                        (
                            cust.id,
                            cust.shop_id,
                            cust.name,
                            cust.name_normalized,
                            cust.phone,
                            cust.created_at,
                        ),
                    )
                return cust
            finally:
                self._close_if_needed(conn)

    def update_customer(
        self,
        shop_id: str,
        customer_id: str,
        name: str | None = None,
        name_normalized: str | None = None,
        phone: str | None = None,
    ) -> Customer:
        with self._lock:
            existing = self.get_customer(shop_id, customer_id)
            if not existing:
                raise DatabaseError(f"Customer not found: {customer_id}")
            new_name = name.strip() if name is not None else existing.name
            new_norm = name_normalized.strip() if name_normalized is not None else existing.name_normalized
            if phone is None:
                new_phone = existing.phone
            else:
                new_phone = phone.strip() if phone.strip() else None
            conn = self._connect()
            try:
                with conn:
                    conn.execute(
                        """
                        UPDATE customers
                        SET name = ?, name_normalized = ?, phone = ?
                        WHERE shop_id = ? AND id = ?
                        """,
                        (new_name, new_norm, new_phone, shop_id, customer_id),
                    )
                return Customer(
                    id=customer_id,
                    shop_id=shop_id,
                    name=new_name,
                    name_normalized=new_norm,
                    phone=new_phone,
                    created_at=existing.created_at,
                )
            finally:
                self._close_if_needed(conn)

    def insert_transaction(self, txn: Transaction) -> Transaction:
        with self._lock:
            conn = self._connect()
            try:
                with conn:
                    conn.execute(
                        """
                        INSERT INTO transactions (
                            id, shop_id, customer_id, type, amount_paise,
                            description, created_at, reverses_txn_id,
                            idempotency_key, source, raw_transcript
                        )
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            txn.id,
                            txn.shop_id,
                            txn.customer_id,
                            txn.type,
                            txn.amount_paise,
                            txn.description,
                            txn.created_at,
                            txn.reverses_txn_id,
                            txn.idempotency_key,
                            txn.source,
                            txn.raw_transcript,
                        ),
                    )
                return txn
            except sqlite3.IntegrityError as exc:
                existing = self.get_transaction_by_idempotency_key(txn.idempotency_key)
                if existing is not None:
                    raise DuplicateIdempotencyKeyError(txn.idempotency_key, existing) from exc
                raise DatabaseError(f"Database integrity error: {exc}") from exc
            finally:
                self._close_if_needed(conn)

    def get_transaction(self, shop_id: str, txn_id: str) -> Transaction | None:
        with self._lock:
            conn = self._connect()
            try:
                row = conn.execute(
                    """
                    SELECT id, shop_id, customer_id, type, amount_paise, description,
                           created_at, reverses_txn_id, idempotency_key, source, raw_transcript
                    FROM transactions
                    WHERE shop_id = ? AND id = ?
                    """,
                    (shop_id, txn_id),
                ).fetchone()
                return _row_to_transaction(row) if row else None
            finally:
                self._close_if_needed(conn)

    def get_transaction_by_idempotency_key(self, idempotency_key: str) -> Transaction | None:
        with self._lock:
            conn = self._connect()
            try:
                row = conn.execute(
                    """
                    SELECT id, shop_id, customer_id, type, amount_paise, description,
                           created_at, reverses_txn_id, idempotency_key, source, raw_transcript
                    FROM transactions
                    WHERE idempotency_key = ?
                    """,
                    (idempotency_key,),
                ).fetchone()
                return _row_to_transaction(row) if row else None
            finally:
                self._close_if_needed(conn)

    def list_transactions(
        self,
        shop_id: str,
        customer_id: str | None = None,
        txn_type: str | None = None,
        date_from: str | None = None,
        date_to: str | None = None,
    ) -> list[Transaction]:
        clauses = ["shop_id = ?"]
        params: list[Any] = [shop_id]
        if customer_id:
            clauses.append("customer_id = ?")
            params.append(customer_id)
        if txn_type:
            clauses.append("type = ?")
            params.append(txn_type)
        if date_from:
            clauses.append("substr(created_at, 1, 10) >= ?")
            params.append(date_from[:10])
        if date_to:
            clauses.append("substr(created_at, 1, 10) <= ?")
            params.append(date_to[:10])
        where_sql = " AND ".join(clauses)
        with self._lock:
            conn = self._connect()
            try:
                rows = conn.execute(
                    f"""
                    SELECT id, shop_id, customer_id, type, amount_paise, description,
                           created_at, reverses_txn_id, idempotency_key, source, raw_transcript
                    FROM transactions
                    WHERE {where_sql}
                    ORDER BY created_at ASC, rowid ASC
                    """,
                    tuple(params),
                ).fetchall()
                return [_row_to_transaction(r) for r in rows]
            finally:
                self._close_if_needed(conn)

    def get_reversed_txn_ids(self, shop_id: str) -> set[str]:
        with self._lock:
            conn = self._connect()
            try:
                rows = conn.execute(
                    """
                    SELECT reverses_txn_id
                    FROM transactions
                    WHERE shop_id = ? AND type = 'REVERSAL' AND reverses_txn_id IS NOT NULL
                    """,
                    (shop_id,),
                ).fetchall()
                return {r[0] for r in rows if r[0]}
            finally:
                self._close_if_needed(conn)

    def export_csv_zip(self, shop_id: str) -> bytes:
        shop = self.get_shop(shop_id)
        shops = [shop] if shop else []
        customers = self.list_customers(shop_id)
        txns = self.list_transactions(shop_id)
        return _build_csv_zip_bytes(shops, customers, txns)

    def export_sqlite_bytes(self, shop_id: str | None = None) -> bytes:
        with self._lock:
            if not self._is_memory and Path(self._db_path).exists() and shop_id is None:
                return Path(self._db_path).read_bytes()
            tmp_conn = sqlite3.connect(":memory:")
            try:
                src_conn = self._connect()
                try:
                    src_conn.backup(tmp_conn)
                finally:
                    self._close_if_needed(src_conn)
                return tmp_conn.serialize()
            finally:
                tmp_conn.close()

    def restore_from_backup_zip(self, data: bytes) -> dict[str, int]:
        shops, customers, transactions = _parse_csv_zip_bytes(data)
        counts = {"shops": 0, "customers": 0, "transactions": 0}
        with self._lock:
            conn = self._connect()
            try:
                with conn:
                    for s in shops:
                        cur = conn.execute(
                            """
                            INSERT OR IGNORE INTO shops (id, name, pin_hash, language, created_at)
                            VALUES (?, ?, ?, ?, ?)
                            """,
                            (s.id, s.name, s.pin_hash, s.language, s.created_at),
                        )
                        counts["shops"] += cur.rowcount
                    for c in customers:
                        cur = conn.execute(
                            """
                            INSERT OR IGNORE INTO customers (id, shop_id, name, name_normalized, phone, created_at)
                            VALUES (?, ?, ?, ?, ?, ?)
                            """,
                            (c.id, c.shop_id, c.name, c.name_normalized, c.phone, c.created_at),
                        )
                        counts["customers"] += cur.rowcount
                    for t in transactions:
                        cur = conn.execute(
                            """
                            INSERT OR IGNORE INTO transactions (
                                id, shop_id, customer_id, type, amount_paise,
                                description, created_at, reverses_txn_id,
                                idempotency_key, source, raw_transcript
                            )
                            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                            """,
                            (
                                t.id,
                                t.shop_id,
                                t.customer_id,
                                t.type,
                                t.amount_paise,
                                t.description,
                                t.created_at,
                                t.reverses_txn_id,
                                t.idempotency_key,
                                t.source,
                                t.raw_transcript,
                            ),
                        )
                        counts["transactions"] += cur.rowcount
                return counts
            finally:
                self._close_if_needed(conn)

    def restore_from_sqlite_bytes(self, data: bytes) -> dict[str, int]:
        if not data.startswith(b"SQLite format 3\x00"):
            raise DatabaseError("Invalid SQLite database file.")
        src = sqlite3.connect(":memory:")
        try:
            src.deserialize(data)
            tables = {
                r[0]
                for r in src.execute(
                    "SELECT name FROM sqlite_master WHERE type='table'"
                ).fetchall()
            }
            if not {"shops", "customers", "transactions"}.issubset(tables):
                raise DatabaseError("SQLite backup does not contain UdhaarVoice tables.")
            shops = [
                _row_to_shop(r)
                for r in src.execute(
                    "SELECT id, name, pin_hash, language, created_at FROM shops"
                ).fetchall()
            ]
            customers = [
                _row_to_customer(r)
                for r in src.execute(
                    "SELECT id, shop_id, name, name_normalized, phone, created_at FROM customers"
                ).fetchall()
            ]
            transactions = [
                _row_to_transaction(r)
                for r in src.execute(
                    """
                    SELECT id, shop_id, customer_id, type, amount_paise, description,
                           created_at, reverses_txn_id, idempotency_key, source, raw_transcript
                    FROM transactions ORDER BY created_at ASC, rowid ASC
                    """
                ).fetchall()
            ]
        except sqlite3.DatabaseError as exc:
            raise DatabaseError(f"Corrupt SQLite backup: {exc}") from exc
        finally:
            src.close()

        zip_bytes = _build_csv_zip_bytes(shops, customers, transactions)
        return self.restore_from_backup_zip(zip_bytes)


class PostgresRepository(LedgerRepository):
    """Persistent PostgreSQL / Supabase backend using psycopg2."""

    def __init__(self, dsn: str) -> None:
        self._dsn = dsn
        self._lock = threading.RLock()
        self.init_schema()

    @property
    def is_ephemeral(self) -> bool:
        return False

    @property
    def backend_name(self) -> str:
        return "postgres"

    def _connect(self) -> Any:
        import psycopg2

        return psycopg2.connect(self._dsn)

    def init_schema(self) -> None:
        with self._lock:
            conn = self._connect()
            try:
                with conn:
                    with conn.cursor() as cur:
                        cur.execute(
                            """
                            CREATE TABLE IF NOT EXISTS shops (
                                id TEXT PRIMARY KEY,
                                name TEXT NOT NULL,
                                pin_hash TEXT NOT NULL,
                                language TEXT NOT NULL DEFAULT 'en',
                                created_at TEXT NOT NULL
                            );
                            CREATE TABLE IF NOT EXISTS customers (
                                id TEXT PRIMARY KEY,
                                shop_id TEXT NOT NULL REFERENCES shops(id),
                                name TEXT NOT NULL,
                                name_normalized TEXT NOT NULL,
                                phone TEXT,
                                created_at TEXT NOT NULL
                            );
                            CREATE TABLE IF NOT EXISTS transactions (
                                seq BIGSERIAL,
                                id TEXT PRIMARY KEY,
                                shop_id TEXT NOT NULL REFERENCES shops(id),
                                customer_id TEXT NOT NULL REFERENCES customers(id),
                                type TEXT NOT NULL CHECK (type IN ('CREDIT', 'PAYMENT', 'REVERSAL')),
                                amount_paise BIGINT NOT NULL CHECK (amount_paise > 0),
                                description TEXT NOT NULL DEFAULT '',
                                created_at TEXT NOT NULL,
                                reverses_txn_id TEXT REFERENCES transactions(id),
                                idempotency_key TEXT NOT NULL UNIQUE,
                                source TEXT NOT NULL CHECK (source IN ('VOICE', 'MANUAL')),
                                raw_transcript TEXT
                            );
                            CREATE INDEX IF NOT EXISTS idx_pg_customers_shop ON customers(shop_id);
                            CREATE INDEX IF NOT EXISTS idx_pg_customers_norm ON customers(shop_id, name_normalized);
                            CREATE INDEX IF NOT EXISTS idx_pg_txns_shop_cust ON transactions(shop_id, customer_id, created_at);
                            CREATE INDEX IF NOT EXISTS idx_pg_txns_reverses ON transactions(reverses_txn_id);
                            """
                        )
            finally:
                conn.close()

    def list_shops(self) -> list[Shop]:
        with self._lock:
            conn = self._connect()
            try:
                with conn.cursor() as cur:
                    cur.execute(
                        "SELECT id, name, pin_hash, language, created_at FROM shops ORDER BY created_at ASC"
                    )
                    return [_row_to_shop(r) for r in cur.fetchall()]
            finally:
                conn.close()

    def get_shop(self, shop_id: str) -> Shop | None:
        with self._lock:
            conn = self._connect()
            try:
                with conn.cursor() as cur:
                    cur.execute(
                        "SELECT id, name, pin_hash, language, created_at FROM shops WHERE id = %s",
                        (shop_id,),
                    )
                    row = cur.fetchone()
                    return _row_to_shop(row) if row else None
            finally:
                conn.close()

    def create_shop(
        self,
        name: str,
        pin_hash: str,
        language: str = "en",
        shop_id: str | None = None,
        created_at: str | None = None,
    ) -> Shop:
        shop = Shop(
            id=shop_id or f"shop_{uuid.uuid4().hex[:10]}",
            name=name.strip(),
            pin_hash=pin_hash,
            language=language or "en",
            created_at=created_at or now_ist_iso(),
        )
        with self._lock:
            conn = self._connect()
            try:
                with conn:
                    with conn.cursor() as cur:
                        cur.execute(
                            "INSERT INTO shops (id, name, pin_hash, language, created_at) VALUES (%s, %s, %s, %s, %s)",
                            (shop.id, shop.name, shop.pin_hash, shop.language, shop.created_at),
                        )
                return shop
            finally:
                conn.close()

    def update_shop_settings(
        self,
        shop_id: str,
        name: str | None = None,
        pin_hash: str | None = None,
        language: str | None = None,
    ) -> Shop:
        existing = self.get_shop(shop_id)
        if not existing:
            raise DatabaseError(f"Shop not found: {shop_id}")
        new_name = name.strip() if name is not None else existing.name
        new_pin_hash = pin_hash if pin_hash is not None else existing.pin_hash
        new_lang = language if language is not None else existing.language
        with self._lock:
            conn = self._connect()
            try:
                with conn:
                    with conn.cursor() as cur:
                        cur.execute(
                            "UPDATE shops SET name = %s, pin_hash = %s, language = %s WHERE id = %s",
                            (new_name, new_pin_hash, new_lang, shop_id),
                        )
                return Shop(
                    id=shop_id,
                    name=new_name,
                    pin_hash=new_pin_hash,
                    language=new_lang,
                    created_at=existing.created_at,
                )
            finally:
                conn.close()

    def list_customers(self, shop_id: str) -> list[Customer]:
        with self._lock:
            conn = self._connect()
            try:
                with conn.cursor() as cur:
                    cur.execute(
                        """
                        SELECT id, shop_id, name, name_normalized, phone, created_at
                        FROM customers WHERE shop_id = %s ORDER BY name ASC
                        """,
                        (shop_id,),
                    )
                    return [_row_to_customer(r) for r in cur.fetchall()]
            finally:
                conn.close()

    def get_customer(self, shop_id: str, customer_id: str) -> Customer | None:
        with self._lock:
            conn = self._connect()
            try:
                with conn.cursor() as cur:
                    cur.execute(
                        """
                        SELECT id, shop_id, name, name_normalized, phone, created_at
                        FROM customers WHERE shop_id = %s AND id = %s
                        """,
                        (shop_id, customer_id),
                    )
                    row = cur.fetchone()
                    return _row_to_customer(row) if row else None
            finally:
                conn.close()

    def create_customer(
        self,
        shop_id: str,
        name: str,
        name_normalized: str,
        phone: str | None = None,
        customer_id: str | None = None,
        created_at: str | None = None,
    ) -> Customer:
        cust = Customer(
            id=customer_id or f"cust_{uuid.uuid4().hex[:10]}",
            shop_id=shop_id,
            name=name.strip(),
            name_normalized=name_normalized.strip(),
            phone=phone.strip() if phone and phone.strip() else None,
            created_at=created_at or now_ist_iso(),
        )
        with self._lock:
            conn = self._connect()
            try:
                with conn:
                    with conn.cursor() as cur:
                        cur.execute(
                            """
                            INSERT INTO customers (id, shop_id, name, name_normalized, phone, created_at)
                            VALUES (%s, %s, %s, %s, %s, %s)
                            """,
                            (
                                cust.id,
                                cust.shop_id,
                                cust.name,
                                cust.name_normalized,
                                cust.phone,
                                cust.created_at,
                            ),
                        )
                return cust
            finally:
                conn.close()

    def update_customer(
        self,
        shop_id: str,
        customer_id: str,
        name: str | None = None,
        name_normalized: str | None = None,
        phone: str | None = None,
    ) -> Customer:
        existing = self.get_customer(shop_id, customer_id)
        if not existing:
            raise DatabaseError(f"Customer not found: {customer_id}")
        new_name = name.strip() if name is not None else existing.name
        new_norm = name_normalized.strip() if name_normalized is not None else existing.name_normalized
        new_phone = existing.phone if phone is None else (phone.strip() if phone.strip() else None)
        with self._lock:
            conn = self._connect()
            try:
                with conn:
                    with conn.cursor() as cur:
                        cur.execute(
                            """
                            UPDATE customers SET name = %s, name_normalized = %s, phone = %s
                            WHERE shop_id = %s AND id = %s
                            """,
                            (new_name, new_norm, new_phone, shop_id, customer_id),
                        )
                return Customer(
                    id=customer_id,
                    shop_id=shop_id,
                    name=new_name,
                    name_normalized=new_norm,
                    phone=new_phone,
                    created_at=existing.created_at,
                )
            finally:
                conn.close()

    def insert_transaction(self, txn: Transaction) -> Transaction:
        import psycopg2

        with self._lock:
            conn = self._connect()
            try:
                with conn:
                    with conn.cursor() as cur:
                        cur.execute(
                            """
                            INSERT INTO transactions (
                                id, shop_id, customer_id, type, amount_paise,
                                description, created_at, reverses_txn_id,
                                idempotency_key, source, raw_transcript
                            )
                            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                            """,
                            (
                                txn.id,
                                txn.shop_id,
                                txn.customer_id,
                                txn.type,
                                txn.amount_paise,
                                txn.description,
                                txn.created_at,
                                txn.reverses_txn_id,
                                txn.idempotency_key,
                                txn.source,
                                txn.raw_transcript,
                            ),
                        )
                return txn
            except psycopg2.IntegrityError as exc:
                existing = self.get_transaction_by_idempotency_key(txn.idempotency_key)
                if existing is not None:
                    raise DuplicateIdempotencyKeyError(txn.idempotency_key, existing) from exc
                raise DatabaseError(f"Postgres integrity error: {exc}") from exc
            finally:
                conn.close()

    def get_transaction(self, shop_id: str, txn_id: str) -> Transaction | None:
        with self._lock:
            conn = self._connect()
            try:
                with conn.cursor() as cur:
                    cur.execute(
                        """
                        SELECT id, shop_id, customer_id, type, amount_paise, description,
                               created_at, reverses_txn_id, idempotency_key, source, raw_transcript
                        FROM transactions WHERE shop_id = %s AND id = %s
                        """,
                        (shop_id, txn_id),
                    )
                    row = cur.fetchone()
                    return _row_to_transaction(row) if row else None
            finally:
                conn.close()

    def get_transaction_by_idempotency_key(self, idempotency_key: str) -> Transaction | None:
        with self._lock:
            conn = self._connect()
            try:
                with conn.cursor() as cur:
                    cur.execute(
                        """
                        SELECT id, shop_id, customer_id, type, amount_paise, description,
                               created_at, reverses_txn_id, idempotency_key, source, raw_transcript
                        FROM transactions WHERE idempotency_key = %s
                        """,
                        (idempotency_key,),
                    )
                    row = cur.fetchone()
                    return _row_to_transaction(row) if row else None
            finally:
                conn.close()

    def list_transactions(
        self,
        shop_id: str,
        customer_id: str | None = None,
        txn_type: str | None = None,
        date_from: str | None = None,
        date_to: str | None = None,
    ) -> list[Transaction]:
        clauses = ["shop_id = %s"]
        params: list[Any] = [shop_id]
        if customer_id:
            clauses.append("customer_id = %s")
            params.append(customer_id)
        if txn_type:
            clauses.append("type = %s")
            params.append(txn_type)
        if date_from:
            clauses.append("SUBSTRING(created_at, 1, 10) >= %s")
            params.append(date_from[:10])
        if date_to:
            clauses.append("SUBSTRING(created_at, 1, 10) <= %s")
            params.append(date_to[:10])
        where_sql = " AND ".join(clauses)
        with self._lock:
            conn = self._connect()
            try:
                with conn.cursor() as cur:
                    cur.execute(
                        f"""
                        SELECT id, shop_id, customer_id, type, amount_paise, description,
                               created_at, reverses_txn_id, idempotency_key, source, raw_transcript
                        FROM transactions WHERE {where_sql}
                        ORDER BY created_at ASC, seq ASC
                        """,
                        tuple(params),
                    )
                    return [_row_to_transaction(r) for r in cur.fetchall()]
            finally:
                conn.close()

    def get_reversed_txn_ids(self, shop_id: str) -> set[str]:
        with self._lock:
            conn = self._connect()
            try:
                with conn.cursor() as cur:
                    cur.execute(
                        """
                        SELECT reverses_txn_id FROM transactions
                        WHERE shop_id = %s AND type = 'REVERSAL' AND reverses_txn_id IS NOT NULL
                        """,
                        (shop_id,),
                    )
                    return {r[0] for r in cur.fetchall() if r[0]}
            finally:
                conn.close()

    def export_csv_zip(self, shop_id: str) -> bytes:
        shop = self.get_shop(shop_id)
        shops = [shop] if shop else []
        customers = self.list_customers(shop_id)
        txns = self.list_transactions(shop_id)
        return _build_csv_zip_bytes(shops, customers, txns)

    def export_sqlite_bytes(self, shop_id: str | None = None) -> bytes:
        mem_repo = SQLiteRepository(":memory:")
        shops = [self.get_shop(shop_id)] if shop_id else self.list_shops()
        shops = [s for s in shops if s is not None]
        customers: list[Customer] = []
        txns: list[Transaction] = []
        for s in shops:
            customers.extend(self.list_customers(s.id))
            txns.extend(self.list_transactions(s.id))
        mem_repo.restore_from_backup_zip(_build_csv_zip_bytes(shops, customers, txns))
        return mem_repo.export_sqlite_bytes()

    def restore_from_backup_zip(self, data: bytes) -> dict[str, int]:
        shops, customers, transactions = _parse_csv_zip_bytes(data)
        counts = {"shops": 0, "customers": 0, "transactions": 0}
        with self._lock:
            conn = self._connect()
            try:
                with conn:
                    with conn.cursor() as cur:
                        for s in shops:
                            cur.execute(
                                """
                                INSERT INTO shops (id, name, pin_hash, language, created_at)
                                VALUES (%s, %s, %s, %s, %s) ON CONFLICT (id) DO NOTHING
                                """,
                                (s.id, s.name, s.pin_hash, s.language, s.created_at),
                            )
                            counts["shops"] += cur.rowcount
                        for c in customers:
                            cur.execute(
                                """
                                INSERT INTO customers (id, shop_id, name, name_normalized, phone, created_at)
                                VALUES (%s, %s, %s, %s, %s, %s) ON CONFLICT (id) DO NOTHING
                                """,
                                (c.id, c.shop_id, c.name, c.name_normalized, c.phone, c.created_at),
                            )
                            counts["customers"] += cur.rowcount
                        for t in transactions:
                            cur.execute(
                                """
                                INSERT INTO transactions (
                                    id, shop_id, customer_id, type, amount_paise,
                                    description, created_at, reverses_txn_id,
                                    idempotency_key, source, raw_transcript
                                )
                                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                                ON CONFLICT DO NOTHING
                                """,
                                (
                                    t.id,
                                    t.shop_id,
                                    t.customer_id,
                                    t.type,
                                    t.amount_paise,
                                    t.description,
                                    t.created_at,
                                    t.reverses_txn_id,
                                    t.idempotency_key,
                                    t.source,
                                    t.raw_transcript,
                                ),
                            )
                            counts["transactions"] += cur.rowcount
                return counts
            finally:
                conn.close()

    def restore_from_sqlite_bytes(self, data: bytes) -> dict[str, int]:
        temp_repo = SQLiteRepository(":memory:")
        temp_repo.restore_from_sqlite_bytes(data)
        shops = temp_repo.list_shops()
        customers: list[Customer] = []
        txns: list[Transaction] = []
        for s in shops:
            customers.extend(temp_repo.list_customers(s.id))
            txns.extend(temp_repo.list_transactions(s.id))
        return self.restore_from_backup_zip(_build_csv_zip_bytes(shops, customers, txns))


def get_repository(
    database_url: str | None = None,
    sqlite_path: str | Path = "udhaarvoice.db",
) -> LedgerRepository:
    """Instantiate the configured repository backend (Postgres if URL provided, else SQLite)."""
    dsn = (database_url or os.getenv("DATABASE_URL") or os.getenv("SUPABASE_DB_URL") or "").strip()
    if dsn:
        return PostgresRepository(dsn)
    return SQLiteRepository(sqlite_path)


def seed_demo_data(
    repo: LedgerRepository,
    normalize_fn: Any,
    default_pin: str = "1234",
    shop_id: str = "shop_demo",
) -> Shop | None:
    """Seed demo shop, customers (including Suresh & Suresh Kumar), and initial ledger entries on first run."""
    existing_shops = repo.list_shops()
    if existing_shops:
        return existing_shops[0]

    shop = repo.create_shop(
        name="Lakshmi Kirana Store",
        pin_hash=hash_pin(default_pin),
        language="en",
        shop_id=shop_id,
    )

    suresh = repo.create_customer(
        shop_id=shop.id,
        name="Suresh",
        name_normalized=normalize_fn("Suresh"),
        phone="+919876543210",
        customer_id="cust_suresh",
    )
    suresh_kumar = repo.create_customer(
        shop_id=shop.id,
        name="Suresh Kumar",
        name_normalized=normalize_fn("Suresh Kumar"),
        phone=None,
        customer_id="cust_suresh_kumar",
    )
    ravi = repo.create_customer(
        shop_id=shop.id,
        name="Ravi Sharma",
        name_normalized=normalize_fn("Ravi Sharma"),
        phone=None,
        customer_id="cust_ravi",
    )
    meena = repo.create_customer(
        shop_id=shop.id,
        name="Meena Devi",
        name_normalized=normalize_fn("Meena Devi"),
        phone=None,
        customer_id="cust_meena",
    )
    karthik = repo.create_customer(
        shop_id=shop.id,
        name="Karthik",
        name_normalized=normalize_fn("Karthik"),
        phone=None,
        customer_id="cust_karthik",
    )

    now = datetime.now(IST).replace(microsecond=0)
    yesterday = (now - timedelta(days=1)).isoformat()
    two_days_ago = (now - timedelta(days=2)).isoformat()
    today_morning = now.replace(hour=9, minute=30, second=0).isoformat()

    demo_txns = [
        Transaction(
            id="txn_demo_1",
            shop_id=shop.id,
            customer_id=suresh.id,
            type="CREDIT",
            amount_paise=85000,
            description="Rice 10kg, Toor Dal 2kg",
            created_at=two_days_ago,
            reverses_txn_id=None,
            idempotency_key="demo_seed_1",
            source="VOICE",
            raw_transcript="Suresh ku 850 rupees rice and dal udhaar",
        ),
        Transaction(
            id="txn_demo_2",
            shop_id=shop.id,
            customer_id=suresh.id,
            type="PAYMENT",
            amount_paise=35000,
            description="Cash payment",
            created_at=yesterday,
            reverses_txn_id=None,
            idempotency_key="demo_seed_2",
            source="VOICE",
            raw_transcript="Suresh ne 350 rupees diya",
        ),
        Transaction(
            id="txn_demo_3",
            shop_id=shop.id,
            customer_id=suresh_kumar.id,
            type="CREDIT",
            amount_paise=42000,
            description="Cooking oil, Sugar",
            created_at=yesterday,
            reverses_txn_id=None,
            idempotency_key="demo_seed_3",
            source="MANUAL",
            raw_transcript=None,
        ),
        Transaction(
            id="txn_demo_4",
            shop_id=shop.id,
            customer_id=ravi.id,
            type="CREDIT",
            amount_paise=125000,
            description="Atta 10kg, Ghee",
            created_at=two_days_ago,
            reverses_txn_id=None,
            idempotency_key="demo_seed_4",
            source="VOICE",
            raw_transcript="Ravi Sharma ko 1250 udhaar likho",
        ),
        Transaction(
            id="txn_demo_5",
            shop_id=shop.id,
            customer_id=meena.id,
            type="CREDIT",
            amount_paise=30000,
            description="Milk, Bread, Tea",
            created_at=yesterday,
            reverses_txn_id=None,
            idempotency_key="demo_seed_5",
            source="VOICE",
            raw_transcript="Meena Devi 300 rupees udhaar",
        ),
        Transaction(
            id="txn_demo_6",
            shop_id=shop.id,
            customer_id=meena.id,
            type="REVERSAL",
            amount_paise=30000,
            description="Reversal: wrong amount (corrected to ₹280)",
            created_at=yesterday,
            reverses_txn_id="txn_demo_5",
            idempotency_key="demo_seed_6",
            source="MANUAL",
            raw_transcript=None,
        ),
        Transaction(
            id="txn_demo_7",
            shop_id=shop.id,
            customer_id=meena.id,
            type="CREDIT",
            amount_paise=28000,
            description="Milk, Bread, Tea (corrected)",
            created_at=yesterday,
            reverses_txn_id="txn_demo_5",
            idempotency_key="demo_seed_7",
            source="MANUAL",
            raw_transcript=None,
        ),
        Transaction(
            id="txn_demo_8",
            shop_id=shop.id,
            customer_id=karthik.id,
            type="CREDIT",
            amount_paise=64000,
            description="Groceries",
            created_at=today_morning,
            reverses_txn_id=None,
            idempotency_key="demo_seed_8",
            source="VOICE",
            raw_transcript="Karthik 640 rupees credit",
        ),
    ]
    for t in demo_txns:
        repo.insert_transaction(t)
    return shop
