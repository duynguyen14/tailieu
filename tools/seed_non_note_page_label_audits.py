"""Expand label CHECK constraints for DIPLOMATIC_ID_CARD and seed non-DIPLOMATIC_NOTE pages
into dbo.page_label_audits with audit_status='PENDING' (preserving all existing REVIEWED rows).
"""
from __future__ import annotations

import uuid
from pathlib import Path
import pyodbc

ALL_LABELS = (
    "DIPLOMATIC_NOTE",
    "APPLICANT_TABLE",
    "APPLICANT_LIST",
    "VISA_APPLICATION_FORM",
    "TEMPORARY_RESIDENCE_EXTENSION_FORM",
    "PASSPORT_FRONT",
    "DIPLOMATIC_ID_CARD",
    "VISA_STICKER",
    "VISA_REQUEST_OFFICIAL_LETTER",
    "OTHER",
)


def load_env(env_path: Path) -> dict[str, str]:
    env: dict[str, str] = {}
    for line in env_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            env[k.strip()] = v.strip().strip('"').strip("'")
    return env


def main() -> None:
    env = load_env(Path(r"d:\Project Real\THI_THUC\EXTRACT_DOCUMENT\.env"))
    conn_str = (
        f"DRIVER={{{env['DB_DRIVER']}}};"
        f"SERVER={env['DB_SERVER']},{env['DB_PORT']};"
        f"DATABASE={env['DB_NAME']};"
        f"UID={env['DB_USER']};"
        f"PWD={env['DB_PASSWORD']};"
        f"Encrypt=yes;TrustServerCertificate=yes;"
    )
    conn = pyodbc.connect(conn_str, timeout=20, autocommit=False)
    cur = conn.cursor()

    in_sql = ", ".join(f"N'{lbl}'" for lbl in ALL_LABELS)

    # 1. Inspect and expand CHECK constraints on annotation_pages & page_label_audits
    cur.execute(
        """
        SELECT OBJECT_NAME(parent_object_id) AS tbl, name, definition
        FROM sys.check_constraints
        WHERE OBJECT_NAME(parent_object_id) IN (N'annotation_pages', N'page_label_audits')
        ORDER BY tbl, name
        """
    )
    constraints = cur.fetchall()
    print("=== EXISTING CHECK CONSTRAINTS ===")
    for tbl, cname, cdef in constraints:
        print(f"  {tbl}.{cname}: {cdef}")
        if "PASSPORT_FRONT" in cdef and "DIPLOMATIC_ID_CARD" not in cdef:
            # Determine column name from definition
            col = None
            for cand in ("original_label", "audited_label", "model_predicted_label", "label"):
                if f"[{cand}]" in cdef:
                    col = cand
                    break
            if col is None:
                continue
            nullable = "IS NULL" in cdef.upper()
            expr = f"([{col}] IS NULL OR [{col}] IN ({in_sql}))" if nullable else f"([{col}] IN ({in_sql}))"
            print(f"  -> Expanding {tbl}.{cname} on column [{col}] to include DIPLOMATIC_ID_CARD...")
            cur.execute(f"ALTER TABLE dbo.[{tbl}] DROP CONSTRAINT [{cname}]")
            cur.execute(f"ALTER TABLE dbo.[{tbl}] WITH CHECK ADD CONSTRAINT [{cname}] CHECK {expr}")

    # 2. Seed all first-pass REVIEWED non-DIPLOMATIC_NOTE pages not already active in page_label_audits
    cur.execute(
        """
        INSERT INTO dbo.page_label_audits
            (id, page_id, original_label, audited_label, audit_status, is_active, source_reviewed_at, created_at, updated_at)
        SELECT
            LOWER(CONVERT(NVARCHAR(36), NEWID())),
            p.id,
            p.label,
            NULL,
            N'PENDING',
            1,
            p.reviewed_at,
            SYSUTCDATETIME(),
            SYSUTCDATETIME()
        FROM dbo.annotation_pages p
        JOIN dbo.annotation_documents d ON d.id = p.document_id
        WHERE p.review_status = N'REVIEWED'
          AND p.label IS NOT NULL
          AND p.label <> N'DIPLOMATIC_NOTE'
          AND NOT EXISTS (
              SELECT 1 FROM dbo.page_label_audits a
              WHERE a.page_id = p.id AND a.is_active = 1
          )
        """
    )
    inserted = cur.rowcount
    conn.commit()
    print(f"\nCommitted {inserted} new PENDING rows into dbo.page_label_audits.")

    # 3. Verify final summary
    print("\n=== FINAL page_label_audits SUMMARY ===")
    for row in cur.execute(
        """
        SELECT audit_status, original_label, COUNT(*)
        FROM dbo.page_label_audits
        WHERE is_active = 1
        GROUP BY audit_status, original_label
        ORDER BY audit_status, COUNT(*) DESC
        """
    ):
        print(f"  {row[0]:10s} | {row[1]:32s} : {row[2]}")

    cur.execute(
        """
        SELECT
            COUNT(*) AS total_pages,
            SUM(CASE WHEN audit_status = N'PENDING' THEN 1 ELSE 0 END) AS pending_pages,
            SUM(CASE WHEN audit_status = N'REVIEWED' THEN 1 ELSE 0 END) AS reviewed_pages
        FROM dbo.page_label_audits
        WHERE is_active = 1
        """
    )
    print("Totals:", cur.fetchone())
    conn.close()


if __name__ == "__main__":
    main()
