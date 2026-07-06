"""Build the 5 binary task datasets (macro, scope, data, metodologia, calendario)
from the legacy datasets in data/legacy/ plus generated examples.

Usage: python scripts/build_datasets.py
"""
import csv
import re
from collections import Counter
from pathlib import Path

DATA_DIR = Path("data")
LEGACY_DIR = DATA_DIR / "legacy"

# --- classification patterns over legacy rows (texts have no tildes) ---

# legacy macro=0 rows that are actually macroeconomic (other scope)
ECON_RE = re.compile(r"\b(ipc|inflacion|tpm|tasa de politica monetaria|desempleo)\b")

# anaphoric / context-dependent texts: ambiguous for macro and scope heads
CONTEXTUAL_RE = re.compile(
    r"\b(eso|esa|ese|aquello|anterior|su|sus|mencionaste|dijiste)\b|^ahora\b|^y ",
)

# publication-schedule questions currently labeled methodology
CALENDAR_RE = re.compile(
    r"cuando se publica|rezago|calendario de publicacion|calendario del pib"
    r"|fechas de publicacion|fechas oficiales de publicacion|proxima fecha"
)
CALENDAR_EXCLUDE_RE = re.compile(r"efecto calendario|fuente oficial|ya publicada|estacionalidad")

# off-topic rows that still request a number ("dame la cifra de poblacion mundial"):
# they are not valid negatives for the data head
VALUE_REQUEST_RE = re.compile(r"\b(cifra|valor|dato|numero|lectura|cuanto|cuanta|cuantos)\b")


def read_rows(name: str):
    with open(LEGACY_DIR / name, encoding="utf-8") as file:
        reader = csv.reader(file)
        next(reader)
        return [(row[0].strip(), row[1].strip()) for row in reader if len(row) >= 2 and row[0].strip()]


def is_calendar(text: str) -> bool:
    return bool(CALENDAR_RE.search(text)) and not CALENDAR_EXCLUDE_RE.search(text)


# --- generated examples -------------------------------------------------

# macro indicators outside the PIB/IMACEC scope (article included for grammar)
OTHER_INDICATORS = [
    "el dolar",
    "el tipo de cambio",
    "el euro",
    "la uf",
    "la utm",
    "el ipc",
    "la inflacion",
    "la tpm",
    "la tasa de interes",
    "el desempleo",
    "las remuneraciones",
    "la balanza comercial",
    "las exportaciones",
    "las importaciones",
    "el precio del cobre",
    "las reservas internacionales",
]

VALUE_TEMPLATES = [
    "cuanto esta {ind} hoy",
    "cual fue el ultimo dato de {ind}",
    "dame el valor de {ind}",
    "cual es la cifra mas reciente de {ind}",
    "cuanto vario {ind} el ultimo mes",
]

METHOD_TEMPLATES = [
    "que es {ind}",
    "como se calcula {ind}",
    "que mide {ind}",
    "como se define {ind}",
]

CALENDAR_TEMPLATES = [
    "cuando se publica {ind}",
    "cuando sale el proximo dato de {ind}",
    "cual es la fecha de publicacion de {ind}",
    "cuando se actualiza {ind}",
]

PIB_IMACEC_INDICATORS = [
    "el imacec",
    "el pib",
    "el imacec mensual",
    "el pib trimestral",
    "el pib regional",
    "las cuentas nacionales",
]

PIB_IMACEC_CALENDAR_TEMPLATES = [
    "cuando se publica {ind}",
    "cuando sale {ind}",
    "cuando sale el proximo dato de {ind}",
    "que dia se publica {ind}",
    "a que hora se publica {ind}",
    "cual es la fecha de publicacion de {ind}",
    "cuando es la proxima publicacion de {ind}",
    "calendario de publicacion de {ind}",
    "cuando estara disponible {ind} de este mes",
    "en que fecha sale {ind}",
    "cuando conoceremos {ind} de marzo",
    "fecha del proximo {ind}",
]

# context-dependent calendar questions (excluded from macro/scope)
CONTEXTUAL_CALENDAR = [
    "cuando se publica eso",
    "cuando sale el proximo dato",
    "cuando es la proxima publicacion",
    "que dia sale el proximo dato",
    "cuando se actualiza ese indicador",
    "cual es la fecha de la proxima publicacion",
    "cuando sale la siguiente cifra",
    "cuando estara disponible el proximo dato",
    "cuando publican la actualizacion de eso",
    "en que fecha sale el proximo dato",
]

EXTRA_OFFTOPIC = [
    "hola como estas",
    "buenos dias",
    "buenas noches",
    "hola bot",
    "que tal",
    "como te llamas",
    "quien eres",
    "que puedes hacer",
    "en que me puedes ayudar",
    "cuentame un chiste",
    "que hora es",
    "que dia es hoy",
    "como estara el clima manana",
    "cual es la capital de francia",
    "traduce esto al ingles",
    "escribe un poema corto",
    "recomiendame un libro",
    "recomiendame una serie",
    "ayudame con mi tarea de historia",
    "resuelve esta ecuacion matematica",
    "dame ideas para un regalo",
    "como hacer pan amasado",
    "cuantas calorias tiene una manzana",
    "que ejercicios sirven para la espalda",
    "como dormir mejor",
    "consejos para una entrevista de trabajo",
    "como redactar un curriculum",
    "cual es el sentido de la vida",
    "hablemos de futbol",
    "quien gano el mundial",
    "letra de una cancion famosa",
    "juguemos a algo",
    "adivina un numero",
    "gracias por todo",
    "eso era todo",
    "nos vemos",
    "hasta luego",
    "chao",
    "muchas gracias por la ayuda",
    "ok gracias",
]


def expand(templates, indicators):
    return [template.format(ind=ind) for template in templates for ind in indicators]


# --- dataset assembly ---------------------------------------------------

def add(rows, text, label):
    """Append (text, label) keeping the first label seen for a text."""
    if text not in rows:
        rows[text] = label


def main() -> None:
    macro_legacy = read_rows("dataset_macro.csv")
    intent_legacy = read_rows("dataset_intent.csv")

    macro_pos = [t for t, l in macro_legacy if l == "1"]
    macro_neg_econ = [t for t, l in macro_legacy if l == "0" and ECON_RE.search(t)]
    macro_neg_off = [t for t, l in macro_legacy if l == "0" and not ECON_RE.search(t)]

    value_rows = [t for t, l in intent_legacy if l == "value"]
    other_rows = [t for t, l in intent_legacy if l == "other"]
    methodology_all = [t for t, l in intent_legacy if l == "methodology"]
    calendar_rows = [t for t in methodology_all if is_calendar(t)]
    methodology_rows = [t for t in methodology_all if not is_calendar(t)]

    standalone_intent = [t for t in value_rows + methodology_rows + calendar_rows if not CONTEXTUAL_RE.search(t)]

    gen_other_value = expand(VALUE_TEMPLATES, OTHER_INDICATORS)
    gen_other_method = expand(METHOD_TEMPLATES, OTHER_INDICATORS)
    gen_other_calendar = expand(CALENDAR_TEMPLATES, OTHER_INDICATORS)
    gen_scope_calendar = expand(PIB_IMACEC_CALENDAR_TEMPLATES, PIB_IMACEC_INDICATORS)
    gen_other_all = gen_other_value + gen_other_method + gen_other_calendar

    datasets = {}

    # macro: macroeconomic question (1) vs greetings / off-topic (0)
    macro = {}
    for text, label in macro_legacy:
        add(macro, text, "1" if label == "1" or ECON_RE.search(text) else "0")
    for text in standalone_intent + gen_other_all + gen_scope_calendar:
        add(macro, text, "1")
    for text in EXTRA_OFFTOPIC:
        add(macro, text, "0")
    datasets["macro"] = macro

    # scope: about PIB/IMACEC (1) vs other macro topics (0)
    scope = {}
    for text in macro_pos:
        add(scope, text, "1")
    for text in standalone_intent + gen_scope_calendar:
        add(scope, text, "1")
    for text in macro_neg_econ + gen_other_all:
        add(scope, text, "0")
    datasets["scope"] = scope

    # data: asks for a value/figure (1) vs everything else (0)
    data = {}
    for text in value_rows + gen_other_value:
        add(data, text, "1")
    for text in methodology_rows + calendar_rows + other_rows:
        add(data, text, "0")
    for text in macro_neg_off + EXTRA_OFFTOPIC:
        if not VALUE_REQUEST_RE.search(text):
            add(data, text, "0")
    for text in gen_other_method + gen_other_calendar + gen_scope_calendar + CONTEXTUAL_CALENDAR:
        add(data, text, "0")
    datasets["data"] = data

    # metodologia: methodology question (1) vs everything else (0)
    metodologia = {}
    for text in methodology_rows + gen_other_method:
        add(metodologia, text, "1")
    for text in value_rows + calendar_rows + other_rows + macro_neg_off + EXTRA_OFFTOPIC:
        add(metodologia, text, "0")
    for text in gen_other_value + gen_other_calendar + gen_scope_calendar + CONTEXTUAL_CALENDAR:
        add(metodologia, text, "0")
    datasets["metodologia"] = metodologia

    # calendario: publication schedule question (1) vs everything else (0)
    calendario = {}
    for text in calendar_rows + gen_scope_calendar + gen_other_calendar + CONTEXTUAL_CALENDAR:
        add(calendario, text, "1")
    for text in value_rows + methodology_rows + other_rows + macro_neg_off + EXTRA_OFFTOPIC:
        add(calendario, text, "0")
    for text in gen_other_value + gen_other_method:
        add(calendario, text, "0")
    datasets["calendario"] = calendario

    for task, rows in datasets.items():
        path = DATA_DIR / f"dataset_{task}.csv"
        with open(path, "w", encoding="utf-8", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(["text", "label"])
            for text, label in rows.items():
                writer.writerow([text, label])
        counts = Counter(rows.values())
        total = sum(counts.values())
        print(f"{path}: total={total} | 1={counts.get('1', 0)} | 0={counts.get('0', 0)}")

    print(f"\ncalendar rows extracted from legacy methodology: {len(calendar_rows)}")
    for text in calendar_rows:
        print(f"  {text}")


if __name__ == "__main__":
    main()
