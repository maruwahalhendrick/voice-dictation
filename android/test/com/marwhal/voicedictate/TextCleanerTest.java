package com.marwhal.voicedictate;

import java.util.List;
import java.util.Map;

/** Standalone JVM unit tests for Android TextCleaner & DefaultDictionary parity with Python engine. */
public final class TextCleanerTest {
    private static int passed = 0;

    private static void assertEq(String label, Object expected, Object actual) {
        if (expected == null ? actual != null : !expected.equals(actual)) {
            throw new AssertionError("FAIL [" + label + "]\n  expected: " + expected + "\n  actual  : " + actual);
        }
        passed++;
    }

    private static void assertTrue(String label, boolean cond) {
        if (!cond) {
            throw new AssertionError("FAIL [" + label + "]");
        }
        passed++;
    }

    public static void main(String[] args) {
        // 1. Clean output (idempotent fences & quotes)
        assertEq("cleanOutput quotes", "hello", TextCleaner.cleanOutput("\"\"hello\"\""));
        assertEq("cleanOutput fence", "Halo bro", TextCleaner.cleanOutput("```text\nHalo bro\n```"));

        // 2. Deterministic filler & stutter cleanup parity
        assertEq("filler+stutter",
                "Oke, Bro. Ceritanya gua cek di katalog.",
                TextCleaner.cleanTranscriptText("Oke, Bro. eh, ceritanya gua cek ee di di katalog."));
        assertEq("standalone hmm sentence",
                "Config. Cron token wise. Tunggu...",
                TextCleaner.cleanTranscriptText("Config. Hmm. Cron token wise. Tunggu..."));
        assertEq("oh + triple word",
                "By the way, lebih sederhana.",
                TextCleaner.cleanTranscriptText("Oh, by the way, lebih lebih lebih sederhana."));
        assertEq("comma stutter",
                "Lalu Canva cuma tempat taruh gambar.",
                TextCleaner.cleanTranscriptText("Lalu Canva, Canva cuma tempat taruh gambar."));
        assertEq("eh negation preserved",
                "Eh, enggak jadi, itu fitur-fitur bener-bener bagus.",
                TextCleaner.cleanTranscriptText("Eh, enggak jadi, itu fitur-fitur bener-bener bagus."));
        assertEq("redup allowlist + dotfile",
                "Tes satu satu pindahin ke .env aja.",
                TextCleaner.cleanTranscriptText("Tes satu satu pindahin ee ke .env aja."));
        assertEq("hyphenated repeat",
                "benar-benar kayak ngejiplak",
                TextCleaner.cleanTranscriptText("benar-benar benar-benar kayak ngejiplak"));
        assertEq("2-word & 3-word repeat",
                "enggak sesuai dan gua enggak ada",
                TextCleaner.cleanTranscriptText("enggak sesuai ee enggak sesuai dan gua enggak ada gua enggak ada gua enggak ada"));
        assertEq("lead E, + mid filler comma",
                "Untuk draft email-nya lebih nyaman.",
                TextCleaner.cleanTranscriptText("E, untuk draft email-nya lebih eh, nyaman."));
        assertEq("pure filler -> empty", "", TextCleaner.cleanTranscriptText("Ee, hmm, oh."));

        // Idempotency
        String once = TextCleaner.cleanTranscriptText("Ee lu cek di di eh reponya ya, hmm. Oh, oke.");
        assertEq("idempotency", once, TextCleaner.cleanTranscriptText(once));

        // 3. Curated corrections parity (single-pass, non-cascading, case-insensitive)
        Map<String, String> c = DefaultDictionary.DEFAULT_CORRECTIONS;
        assertEq("9router + HMW + BSL",
                "Nyalain 9router, cek 9router, logo HMW Stuff, CV HMW Stuff, greeting cards BSL.",
                TextCleaner.applyCorrections(
                        "Nyalain Nighthawk router, cek Nine Router, logo HMW Staff, CV HW Staff, greeting cards PSL.", c));
        assertEq("Maruwahal + Markdown + draft + Naufal + Lynk.id",
                "Publish ke Maruwahal Hendrick, taruh draft email di Markdown, cek Lynk.id, punya Naufal, tugas di Edlink.",
                TextCleaner.applyCorrections(
                        "Publish ke Marwah Hall Hendryk, taruh trafik email di Mac Down, cek linktree, punya novel, tugas di @link.", c));
        assertEq("QR + smart ingest + Pi harness + Super VL + Bro",
                "Bro, tolong buatin QR-nya buat smart ingest di Pi harness pakai NVIDIA Nemotron 3.5 Super VL dan 3.5 Super VL.",
                TextCleaner.applyCorrections(
                        "Pro tolong buat in key ar-nya buat Smart Ingges di P harness pakai Nvidia PL dan 3,5 PL.", c));
        assertEq("LFM3 + indexer + RAG + recursive + deep dive",
                "Buat LFM3 1.7B di Pi harness bukan Hermes, smart ingest, deep dive berita harian, indexer, Retrieval-Augmented Generation, recursive LFM3.",
                TextCleaner.applyCorrections(
                        "Buat alat M3 1,7P di Piharmas bukan Hermas, smart English, deep-tech berita harian, Dexer, retrieval augmented crap, di kursif ALM 3.", c));
        assertEq("pilihan parameter -> billion parameter without breaking pilihan",
                "Model tiga billion parameter punya pilihan desain.",
                TextCleaner.applyCorrections("Model tiga pilihan parameter punya pilihan desain.", c));

        // Non-cascading check
        Map<String, String> chain = TextCleaner.parseCorrectionsText("alpha -> beta\nbeta -> gamma");
        assertEq("non-cascading", "beta", TextCleaner.applyCorrections("alpha", chain));

        // JSON paste parsing from Linux corrections.json
        Map<String, String> fromJson = TextCleaner.parseCorrectionsText("{\"@link\": \"Edlink\", \"linktree\": \"Lynk.id\"}");
        assertEq("json parse @link", "Edlink", fromJson.get("@link"));
        assertEq("json parse linktree", "Lynk.id", fromJson.get("linktree"));

        // Prompt check
        String prompt = TextCleaner.buildPrompt(DefaultDictionary.CORE_GLOSSARY, "App: com.termux");
        assertTrue("faithful prompt", prompt.contains("Do NOT omit") && prompt.contains("Maruwahal Hendrick") && prompt.contains("Termux") && prompt.contains("App: com.termux"));
        assertTrue("no strict remove bias", !prompt.contains("strictly REMOVE"));

        // Default text roundtrip
        List<String> gList = TextCleaner.parseGlossaryText(DefaultDictionary.defaultGlossaryAsText());
        assertEq("core glossary size", DefaultDictionary.CORE_GLOSSARY.size(), gList.size());
        Map<String, String> cMap = TextCleaner.parseCorrectionsText(DefaultDictionary.defaultCorrectionsAsText());
        assertEq("default corrections size", DefaultDictionary.DEFAULT_CORRECTIONS.size(), cMap.size());

        System.out.println("ALL " + passed + " ANDROID JAVA UNIT TESTS PASSED!");
    }
}
