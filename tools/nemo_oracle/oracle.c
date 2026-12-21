// Appended to the pinned CPU translation unit by oracle.sh.
static void dump_row(unsigned pos, const char *tag, int layer, const float *x, unsigned n) {
    char path[80];
    if (layer < 0) snprintf(path, sizeof path, "p%03u_%s.f32", pos, tag);
    else snprintf(path, sizeof path, "p%03u_%s%02d.f32", pos, tag, layer);
    FILE *f = fopen(path, "wb");
    if (!f || fwrite(x, sizeof *x, n, f) != n || fclose(f)) ds4_die_errno("writing", path);
    for (unsigned i = 0; i < n; ++i) {
        if (!isfinite(x[i])) {
            fprintf(stderr, "nonfinite %s[%u]\n", path, i);
            exit(1);
        }
    }
}

int main(int argc, char **argv) {
    if (argc < 4) {
        fprintf(stderr, "usage: %s MODEL.gguf NEW_DIR TOKEN [TOKEN|+ ...]\n", argv[0]);
        return 2;
    }
    static ds4_model model;
    static ds4_weights weights;
    mistral5_ref_state state;
    model_open(&model, argv[1], false, false);
    config_validate_model(&model);
    if (!ds4_model_is_mistral5() || DS4_N_EMBD != 3072) ds4_die("expected Mistral 5 Nano");
    weights_bind(&weights, &model, false, 0, UINT32_MAX, true, false);
    if (mkdir(argv[2], 0755) || chdir(argv[2])) ds4_die_errno("creating new directory", argv[2]);
    const unsigned count = argc - 3;
    float *logits = xmalloc(DS4_N_VOCAB * sizeof *logits);
    mistral5_ref_state_init(&state, count);
    unsigned best = 0;
    for (unsigned p = 0; p < count; ++p) {
        const char *arg = argv[p + 3];
        long token = best;
        if (!p || strcmp(arg, "+")) {
            char *end;
            token = strtol(arg, &end, 10);
            if (end == arg || *end || token < 0 || token >= DS4_N_VOCAB) ds4_die("invalid token ID");
        }
        if (p && getenv("NEMO_MTP")) {
            if (!state.last_h) ds4_die("MTP missing from reference");
            mistral5_ref_mtp_predict(&model, &weights, &state, state.last_h, token, logits);
            dump_row(p, "mtp", -1, logits, DS4_N_VOCAB);
        }
        mistral5_ref_forward_token(&model, &weights, &state, token, p, logits);
        dump_row(p, "logits", -1, logits, DS4_N_VOCAB);
        best = 0;
        for (unsigned i = 1; i < DS4_N_VOCAB; ++i) if (logits[i] > logits[best]) best = i;
        printf("pos=%u token=%ld argmax=%u logit=%.9g\n", p, token, best, logits[best]);
        fflush(stdout);
    }
    free(logits);
    mistral5_ref_state_free(&state);
    ds4_threads_shutdown();
    model_close(&model);
    return 0;
}
