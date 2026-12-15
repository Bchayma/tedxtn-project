"""Normalisation du texte avant l'évaluation (M5).

Les références TEDxTN (transcriptions en tunisien, en alphabet arabe avec
des mots en alphabet latin) et les hypothèses des modèles n'écrivent pas
toujours la même chose de la même façon : voyelles courtes (harakat),
variantes de alif, chiffres arabes ou latins, ponctuation, majuscules...
Ces écarts d'écriture ne sont pas de vraies erreurs de reconnaissance,
mais WER/CER/BLEU les comptent quand même. `normalize` les efface des deux
côtés (référence ET hypothèse) pour mesurer surtout les erreurs de contenu.

On publie toujours les deux versions des scores (brut et normalisé),
pour que le lecteur voie ce que la normalisation change.

La même fonction sert pour l'arabe tunisien (ASR) et pour l'anglais (ST) :
les règles arabes ne touchent pas un texte anglais, et inversement.
"""
import re
import unicodedata

# --- Règles propres à l'alphabet arabe ---------------------------------------

# Harakat (fatha, damma, kasra, tanwin, shadda, sukun) : U+064B à U+0652,
# plus l'alif suscrit U+0670. Rarement écrits dans les références,
# parfois produits par Whisper : on les enlève.
DIACRITICS = re.compile(r"[ً-ْٰ]")

# Tatweel (ـ) : trait d'allongement purement décoratif.
TATWEEL = "ـ"

# Variantes d'une même lettre, ramenées à une forme unique.
#   أ إ آ ٱ -> ا  (alif avec hamza ou madda -> alif simple)
#   ى       -> ي  (alif maqsura -> ya)
# Choix pour ة (ta marbuta) : on la GARDE telle quelle. La remplacer par ه
# fusionnerait des mots différents (ex. le féminin « ة » et le pronom « ه »),
# et les transcriptions TEDxTN l'écrivent de façon assez régulière.
LETTER_MAP = str.maketrans({
    "أ": "ا", "إ": "ا", "آ": "ا", "ٱ": "ا",
    "ى": "ي",
})

# Chiffres arabes-indiens (٠١٢...) et persans (۰۱۲...) -> chiffres latins,
# pour que « ٢ » et « 2 » comptent comme le même mot.
DIGIT_MAP = str.maketrans(
    "٠١٢٣٤٥٦٧٨٩" "۰۱۲۳۴۵۶۷۸۹",
    "0123456789" "0123456789",
)

# --- Ponctuation (arabe et latine) -------------------------------------------

# Toute la ponctuation Unicode (catégories P*) et les symboles (S*) sont
# remplacés par une espace. Cela couvre . , ! ? ; : " ' ( ) - et aussi
# la ponctuation arabe ، ؛ ؟ « ».
# Remplacer par une espace (et non par rien) évite de coller deux mots :
# « bonjour,merci » -> « bonjour merci ».
def _strip_punctuation(text: str) -> str:
    return "".join(
        " " if unicodedata.category(ch)[0] in ("P", "S") else ch
        for ch in text
    )


SPACES = re.compile(r"\s+")


def normalize(text: str) -> str:
    """Retourne `text` normalisé pour le calcul des métriques.

    Étapes, dans l'ordre :
      1. forme Unicode NFKC (unifie les formes de présentation arabes, les espaces spéciales, les ligatures) ;
      2. suppression des harakat et du tatweel ;
      3. unification des alif et de alif maqsura ;
      4. chiffres arabes -> chiffres latins ;
      5. ponctuation et symboles -> espace ;
      6. minuscules (n'agit que sur l'alphabet latin) ;
      7. espaces multiples -> une seule, et bords nettoyés.

    >>> normalize("Ah, 2 months AGO!")
    'ah 2 months ago'
    >>> normalize("أَنَا  ٢ مرّة")
    'انا 2 مرة'
    """
    if text is None:
        return ""
    text = unicodedata.normalize("NFKC", str(text))
    text = DIACRITICS.sub("", text).replace(TATWEEL, "")
    text = text.translate(LETTER_MAP).translate(DIGIT_MAP)
    text = _strip_punctuation(text)
    text = text.lower()
    return SPACES.sub(" ", text).strip()
