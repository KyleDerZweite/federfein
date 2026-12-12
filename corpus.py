"""Build a reproducible synthetic curriculum with scenario-level holdouts."""

import json
import random
from itertools import product
from pathlib import Path

NAMES = "Mira Jonas Nora Luis Amira Jakob Robin Lina Alex Kim".split()
DAYS = [
    "Montag",
    "Dienstag",
    "Mittwoch",
    "Donnerstag",
    "Freitag",
    "Samstag",
    "Sonntag",
    "Montagmorgen",
    "Freitagabend",
    "Samstagmittag",
]
WEEK = [
    "Monday",
    "Tuesday",
    "Wednesday",
    "Thursday",
    "Friday",
    "Saturday",
    "Sunday",
    "Monday morning",
    "Friday evening",
    "Saturday afternoon",
]
TOOLS = "PostgreSQL Docker GitHub Tailscale Grafana Redis Kubernetes Python TypeScript SQLite".split()
SCENARIOS = {
    "de": [
        "Kannst du {name} am {day} vom Bahnhof abholen?",
        "{name} hat am {day} keine Zeit. Wir müssen den Termin verschieben.",
        "Bitte erinnere {name} daran, am {day} den Stromzähler abzulesen.",
        "Am {day} bringt {name} drei Kisten mit, keine vier.",
        "Hallo {name}, der Schlüssel liegt unter der Fußmatte. Leg ihn bitte am {day} wieder zurück. Danke!",
        "Die Rechnung geht am {day} an {name}. Die Lieferadresse bleibt unverändert.",
        "Ich habe mit {name} gesprochen. Der letzte Bus fährt am {day} bereits um 21:15 Uhr.",
        "Warum steht bei {name} im Kalender für {day} noch der alte Treffpunkt?",
    ],
    "en": [
        "Please ask {name} to bring the spare charger on {day}.",
        "Did {name} confirm the reservation for {day}?",
        "Hi {name}, I checked the draft. Please keep the first paragraph and send me a revised copy by {day}.",
        "The recording from {day} belongs to {name}. Do not share it.",
        "On {day}, {name} paid $15 for two tickets.",
        "If the train is late on {day}, call {name} before you leave.",
        "I promised {name} a quiet room for {day}. Can we move the rehearsal upstairs?",
        "The parcel arrived on {day}. {name} found it behind the recycling bin.",
    ],
    "mixed": [
        "{name}, kannst du die Logs für {tool} noch vor dem Stand-up prüfen?",
        "Das Update für {tool} ist durch. {name} übernimmt den Smoke-Test.",
        "Bitte sag {name}, dass der Fehler in {tool} nur auf dem Staging-Server auftritt.",
        "Ich habe die Doku zu {tool} überarbeitet. {name} schaut morgen noch mal drüber. Bitte bis dahin nichts mergen.",
    ],
}


def corpus():
    rng = random.Random(42)
    rows = []
    for category, templates in SCENARIOS.items():
        en = category == "en"
        values = TOOLS if category == "mixed" else WEEK if en else DAYS
        for index, template in enumerate(templates):
            for name, value in product(NAMES, values):
                target = template.format(name=name, day=value, tool=value)
                first, rest = target.split(" ", 1)
                spoken = rng.choice(
                    [
                        target,
                        ("Um, " if en else "Ähm, ") + target,
                        first + " " + target,
                        ("Well, uh, " if en else "Also, äh, ") + target,
                    ]
                )
                if value in DAYS + WEEK and rng.random() < 0.25:
                    wrong = rng.choice([day for day in values if day != value])
                    spoken = spoken.replace(
                        value,
                        wrong + (", sorry, " if en else ", nee, ich meine, ") + value,
                    )
                terms = []
                if rng.random() < 0.7:
                    terms = rng.sample([t for t in TOOLS + NAMES if t not in target], 5)
                    terms.append(value if category == "mixed" else name)
                    rng.shuffle(terms)
                rows.append(
                    dict(
                        target=target,
                        spoken=spoken,
                        lang="en" if en else "de",
                        scenario=f"{category}-{index}",
                        split="validation" if index == len(templates) - 1 else "train",
                        terms=terms,
                        length_scale=rng.choice([0.9, 1.0, 1.1]),
                        voice=rng.choice(
                            ["en_US-lessac-medium", "en_US-ryan-medium"]
                            if en
                            else ["de_DE-thorsten-medium", "de_DE-kerstin-low"]
                        ),
                    )
                )
    rng.shuffle(rows)
    return rows


if __name__ == "__main__":
    path = Path(".local/seeds.jsonl")
    path.parent.mkdir(exist_ok=True)
    rows = corpus()
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )
    print(f"{len(rows)} prompts in {path}")
