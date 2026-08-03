"""
generate_sample_data.py
=======================
Creates 22 skincare/product documentation PDFs in ./data so the RAG
pipeline has a meaningful knowledge base for demos and university viva.

Usage:
    python generate_sample_data.py
"""

from __future__ import annotations

from pathlib import Path

from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer

DATA_DIR = Path("./data")

DOCUMENTS: list[tuple[str, str, str]] = [
    (
        "cerave_hydrating_cleanser.pdf",
        "CeraVe Hydrating Cleanser — Product Sheet",
        """
        Brand: CeraVe | Category: Cleanser | Skin types: Dry, Normal, Sensitive
        Key ingredients: Ceramides (NP, AP, EOP), Hyaluronic Acid, Glycerin.
        Non-foaming cream cleanser that removes impurities while maintaining
        the skin barrier. Fragrance-free. Suitable for morning and night.
        Usage: Apply to wet skin, massage gently, rinse. Follow with moisturizer.
        Warnings: Avoid eye area. Discontinue if irritation occurs.
        Synergies: Pairs well with CeraVe Moisturising Cream and niacinamide serums.
        Conflicts: None significant; mild enough to use with retinoids (use at different
        steps if skin is reactive).
        """,
    ),
    (
        "la_roche_posay_effaclar.pdf",
        "La Roche-Posay Effaclar Duo+ — Product Sheet",
        """
        Brand: La Roche-Posay | Category: Acne Treatment | Skin types: Oily, Acne-prone
        Key ingredients: Niacinamide, Procerad, LHA (lipo-hydroxy acid), Zinc PCA.
        Targets blemishes, residual marks, and excess sebum. Lightweight gel-cream.
        Usage: Apply morning and/or evening after cleansing on entire face.
        Warnings: May increase dryness; introduce slowly if barrier is impaired.
        Conflicts: Avoid stacking with high-strength AHA/BHA peels on the same night.
        Synergies: Gentle cleanser + non-comedogenic SPF daytime.
        """,
    ),
    (
        "the_ordinary_retinol_1.pdf",
        "The Ordinary Retinol 1% in Squalane — Product Sheet",
        """
        Brand: The Ordinary | Category: Retinoid Treatment | Skin types: Experienced users
        Key ingredients: Retinol 1%, Squalane.
        Promotes cell turnover, improves texture and fine lines. Oil-like serum.
        Usage: PM only. Start 1–2 nights/week. Apply after water-based serums.
        ALWAYS use broad-spectrum SPF next day. Pregnancy: avoid retinoids.
        CRITICAL CONFLICTS:
        - Do NOT combine the same night with AHA (glycolic, lactic) or BHA (salicylic).
        - Avoid with Benzoyl Peroxide in the same routine step (oxidation / irritation).
        - Sensitive skin should start with lower percentage (0.2%–0.5%).
        Buffering: Apply moisturizer before or after (sandwich method) to reduce irritation.
        """,
    ),
    (
        "paulas_choice_bha_2.pdf",
        "Paula's Choice 2% BHA Liquid Exfoliant — Product Sheet",
        """
        Brand: Paula's Choice | Category: Chemical Exfoliant (BHA)
        Key ingredients: Salicylic Acid 2%, Green Tea extract.
        Unclogs pores, reduces blackheads, calms redness for oily / combination skin.
        Usage: After cleansing, before other treatments. Start every other night.
        CONFLICTS:
        - Do not use the same night as Retinol / Retinal / Tretinoin.
        - Limit stacking with strong AHA peels.
        Synergies: Niacinamide, ceramides, sunscreen. Patch-test recommended.
        Sensitive skin: begin 1–2x weekly; avoid broken / eczema-flared skin.
        """,
    ),
    (
        "ordinary_glycolic_toning.pdf",
        "The Ordinary Glycolic Acid 7% Toning Solution — Product Sheet",
        """
        Brand: The Ordinary | Category: AHA Exfoliant | Ingredient: Glycolic Acid 7%
        Improves radiance and texture via superficial chemical exfoliation.
        Usage: PM, on dry face after cleansing. Avoid eye contour. Follow with moisturizer.
        Photosensitivity risk — daily SPF is mandatory.
        CONFLICTS:
        - Never combine same night with Retinol, Retinal, or prescription tretinoin.
        - Avoid with other strong acids (pure ascorbic acid peels, high BHA).
        Contraindications: Compromised barrier, active eczema, recent procedures.
        """,
    ),
    (
        "skinceuticals_ce_ferulic.pdf",
        "SkinCeuticals C E Ferulic — Product Sheet",
        """
        Brand: SkinCeuticals | Category: Antioxidant Serum
        Key ingredients: 15% L-Ascorbic Acid (Vitamin C), 1% Alpha Tocopherol (E),
        0.5% Ferulic Acid.
        Neutralizes free radicals, improves firmness and dullness. AM use preferred.
        Usage: After cleansing, before moisturizer and SPF.
        Notes on Niacinamide: Low pH L-ascorbic acid and niacinamide can be used in
        the same routine for many users if separated (C in AM, niacinamide later) or
        if formulations are well-buffered; high concentration stacking may cause flushing.
        Conflicts: Avoid mixing with benzoyl peroxide or pure copper peptides in same step.
        Sensitive skin: Introduce slowly; tingling can occur due to low pH.
        """,
    ),
    (
        "ordinary_niacinamide_zinc.pdf",
        "The Ordinary Niacinamide 10% + Zinc 1% — Product Sheet",
        """
        Brand: The Ordinary | Category: Balancing Serum
        Key ingredients: Niacinamide (Vitamin B3) 10%, Zinc PCA 1%.
        Reduces appearance of blemishes, balances sebum, supports barrier function.
        Suitable for oily, combination, and congested skin. AM and/or PM.
        Synergies: Works well with hyaluronic acid, ceramides, most moisturizers.
        Compatibility: Generally compatible with retinol (different nights preferred
        for sensitive skin). Compatible with BHA when barrier is healthy.
        Notes: 10% may cause flushing in sensitive users — start every other day.
        """,
    ),
    (
        "cetaphil_moisturising_cream.pdf",
        "Cetaphil Moisturising Cream — Product Sheet",
        """
        Brand: Cetaphil | Category: Moisturizer | Skin types: Dry, Sensitive
        Key ingredients: Glycerin, Petrolatum, Sweet Almond Oil, Dimethicone.
        Occlusive-rich cream for barrier repair and dry patches. Fragrance-free.
        Usage: Apply liberally after cleansing; suitable under retinoids (sandwich).
        Synergies: Ideal buffer with active treatments (retinol, acids).
        Conflicts: None typical. Non-comedogenic relative claims vary by individual.
        """,
    ),
    (
        "elisabeth_arden_retinyl.pdf",
        "Retinoid Safety Primer — Clinical FAQ",
        """
        Title: Retinoid Usage & Ingredient Conflict Primer (Educational)
        Retinoids (retinol, retinal, adapalene, tretinoin) accelerate epidermal turnover.
        Common side effects: dryness, peeling, photosensitivity (retinization).
        Absolute routine rules taught in beauty advisory contexts:
        1. Retinol + AHA/BHA same night = high irritation risk. Alternate nights.
        2. Retinol + Benzoyl Peroxide may oxidize retinol and irritate — separate timing.
        3. Always pair with SPF 30+ during daytime.
        4. Pregnancy / breastfeeding: avoid unless prescribed by a physician.
        5. Sensitive / barrier-impaired skin: start low frequency, use moisturizer buffer.
        Skin-type guidance: oily/acne-prone often tolerate better; dry/sensitive need care.
        """,
    ),
    (
        "aha_bha_exfoliation_guide.pdf",
        "AHA vs BHA Exfoliation Guide",
        """
        Educational document: Chemical Exfoliants Overview
        AHA (glycolic, lactic, mandelic): water-soluble; surface dullness, texture,
        mild hyperpigmentation. Better for dry / sun-damaged (lactic is gentler).
        BHA (salicylic): oil-soluble; pores, blackheads, oily & acne-prone skin.
        Frequency: 2–3x weekly typically; daily only if product designed for it and
        skin barrier is intact.
        NEVER combine strong AHA + BHA + Retinol in one night.
        Aftercare: Ceramide moisturizer, avoid scrubbing, sunscreen next day.
        """,
    ),
    (
        "hyaluronic_acid_serum_guide.pdf",
        "Hyaluronic Acid Serums — Hydration Guide",
        """
        Ingredient focus: Hyaluronic Acid (HA) / Sodium Hyaluronate
        Humectant attracting water to epidermis. Multi-molecular weights hydrate layers.
        Skin types: Universal including sensitive and acne-prone (non-occlusive formulas).
        Usage tip: Apply on damp skin then seal with moisturizer to avoid dehydrating
        in low-humidity climates.
        Synergies: Compatible with almost all actives including retinol and vitamin C.
        Conflicts: Minimal. Watch for sticky texture layering errors, not chemistry.
        """,
    ),
    (
        "spf_daily_protection.pdf",
        "Daily SPF for Skincare Routines — FAQ",
        """
        Broad-spectrum SPF 30+ is non-negotiable when using AHAs, BHAs, or retinoids.
        Chemical vs mineral filters: personal preference and irritation profile.
        Reapply every 2 hours with sun exposure. Indoor near windows still matters.
        Product examples: lightweight gel SPF for oily skin; cream SPF for dry skin.
        Common mistake: skipping SPF after night actives — increases pigment risk.
        """,
    ),
    (
        "sensitive_skin_routine.pdf",
        "Sensitive Skin Routine Blueprint",
        """
        Goal: Repair barrier before introducing actives.
        Core steps: Gentle cream cleanser → Ceramide moisturizer → Mineral SPF.
        Introduce one active at a time (e.g., low % niacinamide first).
        Avoid: Fragrance, high % AHAs, 1% retinol, physical scrubs, hot water.
        Patch-test new products for 48 hours on jawline.
        Red-flag advice to reject: Combining peel + retinol for "faster results".
        """,
    ),
    (
        "oily_acne_routine.pdf",
        "Oily & Acne-Prone Routine Blueprint",
        """
        Morning: Gentle gel cleanser → Niacinamide → Lightweight moisturizer → SPF.
        Evening: Cleanser → BHA 2–3x weekly OR Retinol on alternate nights → Moisturizer.
        Do not use BHA and Retinol the same night.
        Spot treatments with benzoyl peroxide: keep away from retinol application zone
        or use on alternate evenings.
        Non-comedogenic moisturizers still recommended — dehydrated oiliness is common.
        """,
    ),
    (
        "dry_skin_routine.pdf",
        "Dry Skin Routine Blueprint",
        """
        Prefer cream cleansers, richer ceramides, occlusives at night.
        Lactic acid is often better tolerated than glycolic for dry skin.
        Retinol: start 0.2–0.3%, sandwich with moisturizer.
        Avoid foaming sulfates and high-frequency exfoliation.
        Humectants (HA, glycerin) must be sealed with emollients/occlusives.
        """,
    ),
    (
        "vitamin_c_stability_guide.pdf",
        "Vitamin C (L-Ascorbic Acid) Stability & Pairing",
        """
        Effective antioxidant typically formulated at pH < 3.5 for L-ascorbic acid.
        Morning application under SPF is ideal for photoprotection synergy.
        Pairing notes:
        - Ferulic acid + Vitamin E increase stability (C E Ferulic pattern).
        - Niacinamide: modern consensus allows same-routine use for most people;
          separate if flushing occurs.
        - Avoid copper peptides in the same application step.
        Oxidation (brown serum) → discard product.
        """,
    ),
    (
        "benzoyl_peroxide_guide.pdf",
        "Benzoyl Peroxide Spot Treatment Guide",
        """
        Antibacterial acne agent (typically 2.5–5% for leave-on).
        Effective for inflammatory acne; can bleach fabrics.
        CONFLICT with Retinol: may increase irritation and reduce retinol stability —
        use on alternate nights or different facial zones.
        Compatible cautiously with BHA if barrier healthy; monitor dryness.
        Moisturize well; do not combine with multiple peels.
        """,
    ),
    (
        "ceramide_barrier_repair.pdf",
        "Ceramides & Barrier Repair Science FAQ",
        """
        Ceramides are lipid molecules that reduce transepidermal water loss (TEWL).
        Use when: over-exfoliated, retinized, eczema-prone, after acids.
        Supportive ingredients: cholesterol, fatty acids (physiological lipid ratio),
        panthenol, centella, glycerin.
        Resume actives only after redness / stinging resolves.
        Harmful advice to avoid: "push through the purge" when skin is cracked/bleeding.
        """,
    ),
    (
        "hyperpigmentation_actives.pdf",
        "Hyperpigmentation Actives Overview",
        """
        Common brightening ingredients: Azelaic acid, Niacinamide, Tranexamic acid,
        Alpha arbutin, Vitamin C, Mandelic acid (gentle AHA).
        Retinoids also help cell turnover of pigmented keratinocytes.
        Mandatory: Daily SPF — without it brightening regimens underperform.
        Sensitive skin: prefer azelaic acid / niacinamide over aggressive peels.
        Do not combine multiple strong acids + retinoid for faster brightening.
        """,
    ),
    (
        "azelaic_acid_sheet.pdf",
        "Azelaic Acid 10% — Product & Ingredient Sheet",
        """
        Category: Multi-benefit treatment (acne, redness, pigment)
        Typical OTC strength: 10%; prescription may be 15–20%.
        Skin types: Sensitive, rosacea-prone, acne-prone often tolerate well.
        Usage: AM and/or PM after cleansing. Can pair with niacinamide.
        Conflicts: Mild; still avoid aggressive multi-acid stacking.
        Synergies: SPF, gentle retinoid on alternate nights for texture.
        """,
    ),
    (
        "pregnancy_safe_skincare.pdf",
        "Pregnancy-Conscious Skincare FAQ",
        """
        Generally avoid without physician approval: Retinoids, high-dose salicylic
        peels, hydroquinone.
        Often considered more acceptable (confirm with obstetrician): Azelaic acid,
        niacinamide, hyaluronic acid, gentle cleansers, mineral SPF, ceramides.
        This document is educational — not medical advice. Always consult a clinician.
        """,
    ),
    (
        "patch_test_protocol.pdf",
        "Patch Testing & Adverse Reaction Protocol",
        """
        Protocol: Apply a pea-sized amount behind ear or on inner arm for 24–48 hours.
        Signs to stop: Intense burning, swelling, hives, blistering.
        Mild tingling with low-pH Vitamin C can be normal; pain is not.
        When layering new actives: introduce one product per 1–2 weeks.
        If over-exfoliated: pause actives, use ceramide cream, cool compress, SPF only.
        Seek medical care for severe allergic reactions.
        """,
    ),
]


def build_pdf(path: Path, title: str, body: str) -> None:
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "TitleCustom",
        parent=styles["Heading1"],
        fontSize=16,
        spaceAfter=12,
        textColor="#1a2e28",
    )
    body_style = ParagraphStyle(
        "BodyCustom",
        parent=styles["BodyText"],
        fontSize=10,
        leading=14,
        spaceAfter=6,
    )

    doc = SimpleDocTemplate(
        str(path),
        pagesize=A4,
        leftMargin=2 * cm,
        rightMargin=2 * cm,
        topMargin=2 * cm,
        bottomMargin=2 * cm,
    )
    story = [
        Paragraph(title, title_style),
        Spacer(1, 0.3 * cm),
    ]
    for para in body.strip().split("\n"):
        line = para.strip()
        if line:
            story.append(Paragraph(line, body_style))
            story.append(Spacer(1, 0.15 * cm))

    doc.build(story)


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Writing {len(DOCUMENTS)} PDFs to {DATA_DIR.resolve()}")
    for filename, title, body in DOCUMENTS:
        out = DATA_DIR / filename
        build_pdf(out, title, body)
        print(f"  OK {out.name}")
    print("Done. Next: python ingest.py --reset")


if __name__ == "__main__":
    main()
