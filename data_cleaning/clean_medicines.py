"""Clean the raw medicine list into the JSON file the backend retriever uses.

Usage:
    python clean_medicines.py                      # raw_medicines.csv -> ../backend/data/medicines.json
    python clean_medicines.py my_list.csv out.json

What it does:
  * trims whitespace and fixes casing ("PANADOL " -> "Panadol")
  * strips strength suffixes from brand names ("Brufen 400mg" -> "Brufen")
    and keeps the original spelling as an alias, so it still matches
  * merges duplicate brands, combining their forms and aliases
  * splits forms / aliases into lists and drops empty values
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
DEFAULT_IN = HERE / "raw_medicines.csv"
DEFAULT_OUT = HERE.parent / "backend" / "data" / "medicines.json"

# "400mg", "625 mg", "1g", "20", "0.5 mcg" at the end of a brand name
STRENGTH_SUFFIX = re.compile(r"\s+\d+(\.\d+)?\s*(mg|g|mcg|ml|iu)?$", re.IGNORECASE)
SPACES = re.compile(r"\s+")


def tidy(text: object) -> str:
    if pd.isna(text):
        return ""
    return SPACES.sub(" ", str(text)).strip()


def _word_case(word: str) -> str:
    if any(ch.isdigit() for ch in word) or word.lower() in {"mg", "g", "mcg", "ml", "iu"}:
        return word.lower()          # "400MG" -> "400mg"
    if word.isupper() and len(word) <= 5:
        return word                  # acronyms: NSAID, PPI
    return word.capitalize()


def nice_case(text: str) -> str:
    """Keep deliberate casing (e.g. 'CaC'), fix ALL CAPS / all lower."""
    if text.isupper() or text.islower():
        return " ".join(_word_case(w) for w in text.split(" "))
    return text


def split_list(text: str) -> list[str]:
    return [tidy(x) for x in text.split(";") if tidy(x)]


def clean(df: pd.DataFrame) -> list[dict]:
    df = df.fillna("")
    for col in df.columns:
        df[col] = df[col].map(tidy)
    df = df[df["brand"] != ""]

    merged: dict[str, dict] = {}
    for row in df.to_dict("records"):
        original_brand = row["brand"]
        base_brand = STRENGTH_SUFFIX.sub("", original_brand).strip()
        key = base_brand.lower()

        aliases = split_list(row["aliases"])
        if base_brand.lower() != original_brand.lower():
            aliases.append(nice_case(original_brand))

        entry = merged.get(key)
        if entry is None:
            entry = {
                "brand": nice_case(base_brand),
                "generic": nice_case(row["generic"]),
                "category": nice_case(row["category"]),
                "purpose": row["purpose"][:1].upper() + row["purpose"][1:],
                "forms": [],
                "aliases": [],
            }
            merged[key] = entry

        for form in split_list(row["forms"]):
            form = form.lower()
            if form not in entry["forms"]:
                entry["forms"].append(form)
        for alias in aliases:
            if alias.lower() != key and alias.lower() not in (a.lower() for a in entry["aliases"]):
                entry["aliases"].append(alias)

    return sorted(merged.values(), key=lambda m: m["brand"].lower())


def main() -> None:
    src = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_IN
    dst = Path(sys.argv[2]) if len(sys.argv) > 2 else DEFAULT_OUT

    raw = pd.read_csv(src, dtype=str)
    medicines = clean(raw)

    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(json.dumps(medicines, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"{len(raw)} raw rows -> {len(medicines)} clean medicines -> {dst}")


if __name__ == "__main__":
    main()
