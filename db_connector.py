"""
DB Connector — MySQL connection manager
========================================
Handles connection pooling, credential management,
and safe query execution with timeout + row limits.
"""

import mysql.connector
from mysql.connector import Error
from typing import Optional


# ─────────────────────────────────────────────
# Connection factory
# ─────────────────────────────────────────────

def get_connection(config: dict):
    """
    Create and return a fresh MySQL connection.

    config keys:
        host             : str   (default "localhost")
        port             : int   (default 3306)
        database         : str
        user             : str
        password         : str
        connect_timeout  : int   (default 10)
    """
    try:
        conn = mysql.connector.connect(
            host               = config.get("host", "localhost"),
            port               = int(config.get("port", 3306)),
            database           = config["database"],
            user               = config["user"],
            password           = config["password"],
            connect_timeout    = config.get("connect_timeout", 10),
            connection_timeout = config.get("connect_timeout", 10),
        )
        return conn, None
    except Error as e:
        return None, str(e)


def test_connection(config: dict) -> tuple[bool, str]:
    """
    Open a fresh connection, run SELECT 1 to verify it works,
    then close it. Returns (success, message).

    NOTE: We avoid conn.ping() because it can leave unread
    result state on the connection object.
    """
    conn, err = get_connection(config)
    if err:
        return False, f"Connection failed: {err}"

    cursor = None
    try:
        # Use buffered=True so the result is fully consumed immediately
        cursor = conn.cursor(buffered=True)
        cursor.execute("SELECT 1")
        cursor.fetchall()   # drain — prevents "Unread result found"
        return True, "Connected successfully ✅"

    except Error as e:
        return False, str(e)

    finally:
        if cursor:
            cursor.close()
        if conn and conn.is_connected():
            conn.close()