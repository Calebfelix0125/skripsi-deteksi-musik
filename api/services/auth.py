"""Register, login, verifikasi sesi, logout. Raw SQL ke PostgreSQL."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

from psycopg.errors import UniqueViolation
from psycopg.rows import dict_row

from api.config import SESSION_TTL_DAYS
from api.db.pool import db
from api.schemas.auth import LoginOut, UserOut
from api.security.password import PasswordError, hash_password, verify_password
from api.security.session import new_token, token_hash


class AuthError(ValueError):
    def __init__(self, message: str, status_code: int = 401):
        super().__init__(message)
        self.status_code = status_code


def register(email: str, password: str, display_name: str | None) -> UserOut:
    try:
        pw = hash_password(password)
    except PasswordError as exc:
        raise AuthError(str(exc), 422) from exc

    with db() as conn, conn.cursor(row_factory=dict_row) as cur:
        try:
            cur.execute(
                """
                INSERT INTO users (email, password_hash, display_name)
                VALUES (%s, %s, %s)
                RETURNING id, email, display_name, created_at
                """,
                (email, pw, display_name),
            )
        except UniqueViolation as exc:
            raise AuthError("Email sudah terdaftar.", 409) from exc
        return UserOut(**cur.fetchone())


def login(email: str, password: str) -> LoginOut:
    with db() as conn, conn.cursor(row_factory=dict_row) as cur:
        cur.execute(
            "SELECT id, email, display_name, created_at, password_hash "
            "FROM users WHERE email = %s",
            (email,),
        )
        row = cur.fetchone()

        # KEPUTUSAN PRODUK: email yang tidak terdaftar dibedakan dari password
        # salah supaya UI bisa mengarahkan user ke tab Daftar. Konsekuensinya,
        # endpoint ini membocorkan email mana yang punya akun (user
        # enumeration); untuk prototipe skripsi ini dianggap dapat diterima.
        # Karena sebabnya memang dibedakan, hash palsu (DUMMY_HASH) untuk
        # menyamakan waktu respons tidak lagi berguna di sini.
        if row is None:
            raise AuthError(
                "Akun tidak terdaftar. Lakukan registrasi akun pada tab Daftar.",
                404)
        if not verify_password(password, row["password_hash"]):
            raise AuthError("Password salah.", 401)

        token = new_token()
        kedaluwarsa = datetime.now(timezone.utc) + timedelta(days=SESSION_TTL_DAYS)
        cur.execute(
            "INSERT INTO sessions (id, user_id, expires_at) VALUES (%s, %s, %s)",
            (token_hash(token), row["id"], kedaluwarsa),
        )
        # Sekalian bersihkan sesi kedaluwarsa milik user ini -- tidak perlu cron.
        cur.execute(
            "DELETE FROM sessions WHERE user_id = %s AND expires_at < now()",
            (row["id"],),
        )
        return LoginOut(
            token=token,
            expires_at=kedaluwarsa,
            user=UserOut(**{k: row[k] for k in
                            ("id", "email", "display_name", "created_at")}),
        )


def user_from_token(token: str) -> UserOut:
    """Dipanggil setiap halaman dimuat ulang. Satu query, sudah ber-index."""
    with db() as conn, conn.cursor(row_factory=dict_row) as cur:
        cur.execute(
            """
            SELECT u.id, u.email, u.display_name, u.created_at
            FROM sessions s
            JOIN users u ON u.id = s.user_id
            WHERE s.id = %s AND s.expires_at > now()
            """,
            (token_hash(token),),
        )
        row = cur.fetchone()
        if row is None:
            raise AuthError("Sesi tidak berlaku atau sudah kedaluwarsa.", 401)
        return UserOut(**row)


def logout(token: str) -> None:
    """Menghapus barisnya, bukan sekadar menandai. Setelah ini token benar-benar
    mati -- itu bedanya dengan JWT, yang tetap sah sampai kedaluwarsa."""
    with db() as conn, conn.cursor() as cur:
        cur.execute("DELETE FROM sessions WHERE id = %s", (token_hash(token),))
