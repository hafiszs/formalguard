from formalguard import Domain, compile_model, format_result, verify


def test_report_shows_status_counterexample_and_domain_notes(claim_setup):
    clf, X = claim_setup
    domain = Domain.from_dataframe(
        X, overrides={"score": {"note": "document completeness score, scale 0-10"}}
    )
    enc = compile_model(clf, domain)

    res = verify(enc, given=lambda x: x["score"] >= 8, always=lambda x: enc.predicts("VALID"))
    text = format_result(res, domain)

    assert "VIOLATED" in text
    assert "signature" in text and "score" in text
    assert "document completeness score" in text


def test_report_for_proved(claim_enc):
    enc = claim_enc
    res = verify(enc, given=lambda x: x["signature"] == 0, always=lambda x: enc.predicts("REJECT"))
    assert "PROVED" in format_result(res)
