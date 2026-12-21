"""add card details, repair floor

Revision ID: c9d2a7f4e1b8
Revises: b4e8f1a2c6d3
Create Date: 2026-12-21 12:00:00.000000

Adds is_rented, commission_free and built_before_1950. Also repairs two parser
mistakes in the rows already stored:

- floor was only read from "3. Geschoss"; "Geschoss 2/5", "Geschoss EG/3" and
  "EG" were missed. Re-read from the key-facts line kept in ``raw``.
- property_type became "house" whenever the address contained "haus" (e.g.
  München-Haidhausen). Only flats are ever searched for.
"""

import re
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = "c9d2a7f4e1b8"
down_revision: Union[str, Sequence[str], None] = "b4e8f1a2c6d3"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

_COLUMNS = ("is_rented", "commission_free", "built_before_1950")


# self-contained copy of realestate.scraper.card_details.parse_floor
def _parse_floor(text: str) -> tuple[int | None, int | None]:
    named = {"EG": 0, "UG": -1}
    m = re.search(r"\bGeschoss\s+(-?\d+|EG|UG)(?:\s*/\s*(\d+))?", text)
    if m:
        floor = named[m.group(1)] if m.group(1) in named else int(m.group(1))
        return floor, int(m.group(2)) if m.group(2) else None
    m = re.search(r"(\d+)\.\s*(?:OG|Geschoss|Obergeschoss)", text, re.I)
    if m:
        return int(m.group(1)), None
    m = re.search(r"\b(EG|UG)\b", text)
    if m:
        return named[m.group(1)], None
    m = re.search(r"\b(\d+)\s+Geschosse\b", text)
    return None, int(m.group(1)) if m else None


def upgrade() -> None:
    """Upgrade schema."""
    with op.batch_alter_table("listings", schema=None) as batch_op:
        for name in _COLUMNS:
            batch_op.add_column(sa.Column(name, sa.Boolean(), nullable=True))

    conn = op.get_bind()
    listings = sa.table(
        "listings",
        sa.column("id", sa.Integer),
        sa.column("floor", sa.Integer),
        sa.column("total_floors", sa.Integer),
        sa.column("property_type", sa.String),
        sa.column("raw", sa.JSON),
    )
    rows = conn.execute(
        sa.select(listings.c.id, listings.c.floor, listings.c.total_floors, listings.c.raw)
    ).all()
    updates = []
    for row in rows:
        floor, total = _parse_floor((row.raw or {}).get("keyfacts") or "")
        new = (
            row.floor if row.floor is not None else floor,
            row.total_floors if row.total_floors is not None else total,
        )
        if new != (row.floor, row.total_floors):
            updates.append({"row_id": row.id, "new_floor": new[0], "new_total": new[1]})
    if updates:
        conn.execute(
            sa.update(listings)
            .where(listings.c.id == sa.bindparam("row_id"))
            .values(floor=sa.bindparam("new_floor"), total_floors=sa.bindparam("new_total")),
            updates,
        )
    conn.execute(
        sa.update(listings)
        .where(listings.c.property_type == "house")
        .values(property_type="apartment")
    )


def downgrade() -> None:
    """Downgrade schema."""
    # the repaired floor and property_type values are correct either way; kept
    with op.batch_alter_table("listings", schema=None) as batch_op:
        for name in reversed(_COLUMNS):
            batch_op.drop_column(name)
