"""Create only the three grounded-review tables. Never alter labels or legacy reviews."""

from app.core.config import get_settings
from app.db.database import Base, Database
from app.db.models import KieGroundedRecord, KieGroundedReviewHead, KieGroundedReviewRevision


def main() -> None:
    database = Database(get_settings())
    try:
        Base.metadata.create_all(
            database.engine,
            tables=[
                KieGroundedRecord.__table__,
                KieGroundedReviewRevision.__table__,
                KieGroundedReviewHead.__table__,
            ],
            checkfirst=True,
        )
    finally:
        database.close()
    print("Grounded review tables are ready. Existing proposals and reviews were not changed.")


if __name__ == "__main__":
    main()
