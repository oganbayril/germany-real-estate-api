"""clear "Frankfurt am Main" districts, repair mistyped postcodes

Revision ID: d5f3b8c1e7a2
Revises: c9d2a7f4e1b8
Create Date: 2026-12-27 12:00:00.000000

Two leftovers of how the scraper read "Quarter, City (plz)" addresses:

- b4e8f1a2c6d3 cleared districts equal to the city, but compared them with our
  slug, so "Frankfurt am Main" (slug "frankfurt") stayed.
- A postcode the seller mistyped, "(2258)" or "(04275 )", wasn't recognised: it
  stayed in the district and ``postal_code`` was left empty.

Data only, and not reversible (the original is still in ``address``).
"""

import re
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = "d5f3b8c1e7a2"
down_revision: Union[str, Sequence[str], None] = "c9d2a7f4e1b8"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

# self-contained copies of realestate.data.features.is_city_name and
# split_postcode: a migration must keep doing the same thing even if app code
# changes later
_UMLAUTS = str.maketrans({"ä": "ae", "ö": "oe", "ü": "ue", "ß": "ss"})
_NAMES = {"frankfurt": "frankfurt am main"}
_POSTCODE_RE = re.compile(r"\s*\((\s*\d[\d\s]*)\)\s*$")


def _is_city(district: str, city: str) -> bool:
    name, slug = (v.strip().lower().translate(_UMLAUTS) for v in (district, city))
    return name in (slug, _NAMES.get(slug))


def upgrade() -> None:
    """Upgrade schema."""
    conn = op.get_bind()
    listings = sa.table(
        "listings",
        sa.column("id", sa.Integer),
        sa.column("city", sa.String),
        sa.column("district", sa.String),
        sa.column("postal_code", sa.String),
    )
    rows = conn.execute(
        sa.select(
            listings.c.id, listings.c.city, listings.c.district, listings.c.postal_code
        ).where(listings.c.district.is_not(None))
    ).all()
    updates = []
    for row in rows:
        district, postal = row.district, row.postal_code
        if match := _POSTCODE_RE.search(district):
            district = district[: match.start()].strip()
            digits = re.sub(r"\s", "", match.group(1))
            if postal is None and len(digits) == 5:
                postal = digits
        if not district or _is_city(district, row.city):
            district = None
        if (district, postal) != (row.district, row.postal_code):
            updates.append({"row_id": row.id, "new_district": district, "new_postal": postal})
    if updates:
        conn.execute(
            sa.update(listings)
            .where(listings.c.id == sa.bindparam("row_id"))
            .values(district=sa.bindparam("new_district"), postal_code=sa.bindparam("new_postal")),
            updates,
        )


def downgrade() -> None:
    """Downgrade schema."""
    # nothing to restore: the original text is still in ``address``
