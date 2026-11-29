"""Freeze prospective product prompts before observing either generation arm."""

SCHEMA = "sdxl-seven-view-prospective-product-screen-v1"
FAMILIES = {
    "ceramic_juicer": "white ceramic lemon squeezer",
    "acrylic_stapler": "transparent blue acrylic stapler",
    "watering_can": "green freestanding watering can with a long spout",
    "metronome": "white mechanical metronome with a visible pendulum",
    "bicycle_bell": "red metal bicycle bell",
    "ice_tray": "purple silicone ice-cube tray",
}
EXCLUDED = (
    "metal_tool_chest", "painted_wooden_stool", "wrenches", "cassette_player",
    "vintage_electric_kettle", "vintage_telephone_wall_clock",
)
TEMPLATE = "Studio product photograph of a single {object}, fully visible and centered against a plain neutral background."


def freeze(digest, config, checkpoint):
    rows = []
    for family, name in FAMILIES.items():
        prompt = TEMPLATE.format(object=name)
        for replica in range(2):
            seed = int(digest(f"{SCHEMA}/{family}/{replica}".encode())[:15], 16)
            rows.append(dict(pair=len(rows), family=family, replicate=replica, seed=seed,
                             prompt=prompt, prompt_SHA256=digest(prompt.encode())))
    return dict(schema=SCHEMA, arms=["base", "cp25"], planned_pairs=len(rows), planned_slots=2 * len(rows),
                samples=rows, config=config, checkpoint=checkpoint, previous_training_and_development_families=list(EXCLUDED),
                primary=dict(rubrics=["single_complete_target_object", "plain_clean_background"],
                             joint_pass="both rubrics accepted by two independent blinded reviewers",
                             review_order="new private random map for each reviewer",
                             effect_gate="paired full-denominator improvement of at least 2/12; CLIP supportive",
                             missing_or_unresolved="joint pass false; retain the original denominator"),
                secondary="OpenAI CLIP ViT-B/32 normalized image-text cosine",
                scope="prompt-only prospective screen", reference_images=0, formal_FID=False)
