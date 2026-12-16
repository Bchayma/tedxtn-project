"""Tests de src/eval sur un petit CSV fait à la main, dont on connaît les scores.

Lancer depuis la racine du dépôt :
    python -m pytest tests/test_eval.py -q
"""
import pandas as pd
import pytest

from src.eval import bleu, cer, chrf, error_report, normalize, score, wer


# --- normalize ---------------------------------------------------------------

def test_normalize_arabic():
    # harakat et shadda enlevés, alif avec hamza -> alif, chiffre arabe -> latin
    assert normalize("أَنَا  ٢ مرّة") == "انا 2 مرة"
    # alif maqsura -> ya, tatweel enlevé, ponctuation arabe enlevée
    assert normalize("عـلى، شنوّة؟") == "علي شنوة"


def test_normalize_latin():
    assert normalize("Ah, 2 months AGO!") == "ah 2 months ago"
    assert normalize("  bonjour,merci  ") == "bonjour merci"
    assert normalize(None) == ""


def test_normalize_keeps_ta_marbuta():
    # choix documenté dans normalize.py : ة n'est pas remplacée par ه
    assert normalize("مدرسة") == "مدرسة"


# --- métriques ----------------------------------------------------------------

def test_wer_cer_known_values():
    # 4 mots de référence, 1 substitution -> WER = 25 %
    assert wer(["a b c d"], ["a b x d"]) == pytest.approx(25.0)
    # 1 phrase parfaite + 1 phrase avec 1 suppression sur 2 mots : 1 / 6 mots
    assert wer(["a b c d", "e f"], ["a b c d", "e"]) == pytest.approx(100 / 6)
    # "abcd" -> "abxd" : 1 caractère faux sur 4
    assert cer(["abcd"], ["abxd"]) == pytest.approx(25.0)


def test_wer_ignores_empty_references():
    assert wer(["", "a b"], ["bruit", "a b"]) == pytest.approx(0.0)


def test_bleu_chrf_bounds():
    refs = ["the cat is on the mat", "there is a dog in the garden"]
    assert bleu(refs, refs) == pytest.approx(100.0)
    assert chrf(refs, refs) == pytest.approx(100.0)
    assert bleu(refs, ["zzz", "yyy"]) == pytest.approx(0.0)


def test_length_mismatch_raises():
    with pytest.raises(ValueError):
        wer(["a"], ["a", "b"])


# --- score() et error_report() sur un CSV --------------------------------------

@pytest.fixture
def asr_csv(tmp_path):
    df = pd.DataFrame({
        "segment_id": ["t1_000", "t1_001", "t2_000"],
        "talk_id": ["t1", "t1", "t2"],
        "split": "test",
        "reference": ["أنا نحب el projet", "شنوة هذا", "Bonjour tout le monde"],
        # 1re : alif différent seulement (disparaît après normalisation)
        # 2e : 1 substitution ; 3e : majuscule + ponctuation seulement
        "hypothesis": ["انا نحب el projet", "شنوة هاذا", "bonjour, tout le monde"],
    })
    path = tmp_path / "asr_whisper-small_zeroshot_test.csv"
    df.to_csv(path, index=False)
    return path


def test_score_raw_vs_normalized(asr_csv, tmp_path):
    out = tmp_path / "metrics.csv"
    res = score(asr_csv, metrics_csv=out).set_index("normalisation")
    # 10 mots de référence.
    # brut : "أنا"≠"انا", "هذا"≠"هاذا", "Bonjour"≠"bonjour," -> 3 substitutions = 30 %
    assert res.loc["brut", "WER"] == pytest.approx(30.0)
    # normalisé : seule "هذا"/"هاذا" reste -> 1 / 10 = 10 %
    assert res.loc["normalisé", "WER"] == pytest.approx(10.0)
    assert res.loc["brut", "module"] == "M2"   # asr_* -> toujours M2
    assert res.loc["brut", "modele"] == "whisper-small"

    # relancer ne crée pas de doublons
    score(asr_csv, metrics_csv=out)
    assert len(pd.read_csv(out)) == 2


def test_parse_name_modules():
    from src.eval.score import parse_name
    assert parse_name("asr_whisper-small_finetuned_test.csv")["module"] == "M2"
    assert parse_name("st_whisper-small_finetuned_test.csv")["module"] == "M3"
    assert parse_name("st_whisper-large-v3_zeroshot_test.csv")["module"] == "M2"
    assert parse_name("cascade_nllb-600m_finetuned_test.csv")["module"] == "M4"
    assert parse_name("cascade_nllb-600m_finetuned_test.csv")["task"] == "st"
    assert parse_name("mt_nllb-600m_finetuned_test.csv")["module"] == "M4"


def test_error_report(asr_csv):
    rep = error_report(asr_csv)
    assert rep["summary"].loc["substitutions (S)", "nombre"] == 1
    assert tuple(rep["confusions"].iloc[0][["référence", "hypothèse"]]) == ("هذا", "هاذا")
    assert set(rep["by_talk"].index) == {"t1", "t2"}
    # 6 mots latins sur 10 ("el projet" + "bonjour tout le monde"), tous corrects
    assert rep["latin"].loc["mots latins seulement", "WER"] == pytest.approx(0.0)
