import sqlite3

from pathlib import Path

from data.simhash import (
    validate_fingerprint,
    fingerprint_to_hex,
    fingerprint_from_hex,
    hamming_distance
)


BAND_COUNT = 4
BAND_BITS = 16
BAND_MASK = (1 << BAND_BITS) - 1


def split_bands(fingerprint):

    validate_fingerprint(fingerprint)

    return tuple(
        (fingerprint >> (i * BAND_BITS)) & BAND_MASK
        for i in range(BAND_COUNT)
    )


class DuplicateIndex:

    def __init__(self, path, cache_mib=32):

        self.path = Path(path)

        self.path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        self.connection = sqlite3.connect(
            self.path,
            timeout=120
        )

        self.connection.execute(
            "PRAGMA journal_mode=WAL"
        )

        self.connection.execute(
            "PRAGMA synchronous=NORMAL"
        )

        self.connection.execute(
            f"PRAGMA cache_size={-int(cache_mib * 1024)}"
        )

        self.connection.execute(
            "PRAGMA temp_store=FILE"
        )

        self.connection.execute(
            "PRAGMA foreign_keys=ON"
        )

        self.create_tables()

    def create_tables(self):

        self.connection.executescript("""
            CREATE TABLE IF NOT EXISTS documents (
                row_id INTEGER PRIMARY KEY,
                document_id TEXT UNIQUE NOT NULL,
                fingerprint TEXT NOT NULL,
                split TEXT NOT NULL,
                mixture TEXT NOT NULL,
                filename TEXT NOT NULL,
                byte_offset INTEGER NOT NULL,
                word_count INTEGER NOT NULL
            );

            CREATE TABLE IF NOT EXISTS bands (
                band_number INTEGER NOT NULL,
                band_value INTEGER NOT NULL,
                document_row INTEGER NOT NULL,

                PRIMARY KEY (
                    band_number,
                    band_value,
                    document_row
                ),

                FOREIGN KEY (document_row)
                    REFERENCES documents(row_id)
            ) WITHOUT ROWID;

            CREATE TABLE IF NOT EXISTS matches (
                first_id TEXT NOT NULL,
                second_id TEXT NOT NULL,
                first_split TEXT NOT NULL,
                second_split TEXT NOT NULL,
                hamming INTEGER NOT NULL,
                jaccard REAL NOT NULL,

                PRIMARY KEY (
                    first_id,
                    second_id
                )
            );
        """)

        self.connection.commit()

    def insert(
        self,
        document_id,
        fingerprint,
        split,
        mixture,
        filename,
        byte_offset,
        word_count
    ):

        cursor = self.connection.execute("""
            INSERT INTO documents (
                document_id,
                fingerprint,
                split,
                mixture,
                filename,
                byte_offset,
                word_count
            )
            VALUES (?, ?, ?, ?, ?, ?, ?)
        """, (
            document_id,
            fingerprint_to_hex(fingerprint),
            split,
            mixture,
            filename,
            byte_offset,
            word_count
        ))

        row_id = cursor.lastrowid

        self.connection.executemany("""
            INSERT INTO bands (
                band_number,
                band_value,
                document_row
            )
            VALUES (?, ?, ?)
        """, [
            (number, value, row_id)
            for number, value
            in enumerate(split_bands(fingerprint))
        ])

        return row_id

    def candidates(
        self,
        fingerprint,
        maximum_distance=3
    ):

        if not 0 <= maximum_distance <= 3:
            raise ValueError(
                "Four-band indexing supports "
                "Hamming thresholds from 0 to 3"
            )

        bands = split_bands(fingerprint)

        cursor = self.connection.execute("""
            SELECT
                document_id,
                fingerprint,
                split,
                mixture,
                filename,
                byte_offset,
                word_count
            FROM documents
            WHERE row_id IN (
                SELECT document_row
                FROM bands
                WHERE band_number = 0
                    AND band_value = ?

                UNION

                SELECT document_row
                FROM bands
                WHERE band_number = 1
                    AND band_value = ?

                UNION

                SELECT document_row
                FROM bands
                WHERE band_number = 2
                    AND band_value = ?

                UNION

                SELECT document_row
                FROM bands
                WHERE band_number = 3
                    AND band_value = ?
            )
            ORDER BY row_id
        """, bands)

        for row in cursor:

            candidate_hash = fingerprint_from_hex(
                row[1]
            )

            distance = hamming_distance(
                fingerprint,
                candidate_hash
            )

            if distance <= maximum_distance:

                yield {
                    "document_id": row[0],
                    "fingerprint": candidate_hash,
                    "split": row[2],
                    "mixture": row[3],
                    "filename": row[4],
                    "byte_offset": row[5],
                    "word_count": row[6],
                    "hamming_distance": distance
                }

    def add_match(
        self,
        first_id,
        second_id,
        first_split,
        second_split,
        distance,
        similarity
    ):

        if first_id > second_id:

            first_id, second_id = (
                second_id,
                first_id
            )

            first_split, second_split = (
                second_split,
                first_split
            )

        self.connection.execute("""
            INSERT OR IGNORE INTO matches (
                first_id,
                second_id,
                first_split,
                second_split,
                hamming,
                jaccard
            )
            VALUES (?, ?, ?, ?, ?, ?)
        """, (
            first_id,
            second_id,
            first_split,
            second_split,
            distance,
            similarity
        ))

    def document_count(self):

        return self.connection.execute(
            "SELECT COUNT(*) FROM documents"
        ).fetchone()[0]

    def match_count(self):

        return self.connection.execute(
            "SELECT COUNT(*) FROM matches"
        ).fetchone()[0]

    def commit(self):

        self.connection.commit()

    def close(self):

        self.connection.commit()

        self.connection.execute(
            "PRAGMA wal_checkpoint(TRUNCATE)"
        )

        self.connection.close()