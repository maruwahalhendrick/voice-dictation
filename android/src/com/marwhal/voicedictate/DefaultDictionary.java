package com.marwhal.voicedictate;

import java.util.Arrays;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/** Curated default glossary and phonetic corrections mirrored from voice-dictation Linux config.py. */
public final class DefaultDictionary {
    private DefaultDictionary() {}

    public static final String DEFAULT_PRIMARY_MODEL = "gemini-3.5-transcribe";
    public static final String DEFAULT_FALLBACK_MODEL = "gemini-3.5-flash-lite";

    public static final List<String> CORE_GLOSSARY = Collections.unmodifiableList(Arrays.asList(
            "Hermes", "AGY", "Antigravity", "NeuralKats", "Forged Lavente", "ThinkPad",
            "Supabase", "GitHub", "Pi CLI", "Pi harness", "LifeOS", "Second Brain", "Nemotron",
            "Nemotron 3.5 Super VL", "NVIDIA NIM", "9router", "HMW Stuff", "BSL", "Edlink",
            "Maruwahal Hendrick", "LFM3", "OMP", "Colab MCP", "Termux"
    ));

    public static final Map<String, String> DEFAULT_CORRECTIONS;

    static {
        LinkedHashMap<String, String> m = new LinkedHashMap<>();
        m.put("@link", "Edlink");
        m.put("3,5 pl", "3.5 Super VL");
        m.put("3.5 pl", "3.5 Super VL");
        m.put("abelti23", "abel-TI23");
        m.put("alat m3", "LFM3");
        m.put("alat m3 1,7p", "LFM3 1.7B");
        m.put("alat m3 1.7p", "LFM3 1.7B");
        m.put("alm 3", "LFM3");
        m.put("alm3", "LFM3");
        m.put("anti gravity", "Antigravity");
        m.put("anti-graph", "Antigravity");
        m.put("anti-gravity", "Antigravity");
        m.put("artex", "ARTEX");
        m.put("at lingua", "Edlink gua");
        m.put("atling", "Edlink");
        m.put("auto loan", "auto-learn");
        m.put("auxilary", "auxiliary");
        m.put("bagian redmi", "bagian README");
        m.put("buat in key ar-nya", "buatin QR-nya");
        m.put("chat gpt", "ChatGPT");
        m.put("collab mcp", "Colab MCP");
        m.put("cv hmw staff", "CV HMW Stuff");
        m.put("cv hmw.stuff", "CV HMW Stuff");
        m.put("cv hw staff", "CV HMW Stuff");
        m.put("cvhmw.stuff", "CV HMW Stuff");
        m.put("deep-tech berita harian", "deep dive berita harian");
        m.put("dengan novel", "dengan Naufal");
        m.put("dexer", "indexer");
        m.put("di kursif", "recursive");
        m.put("di novel", "di Naufal");
        m.put("di redmi", "di README");
        m.put("dikteasi", "diktasi");
        m.put("dikursif", "recursive");
        m.put("dldml", "DDL, DML");
        m.put("fan tuning", "fine-tuning");
        m.put("fashionesia", "Fashionia");
        m.put("fasionia", "Fashionia");
        m.put("file redmi", "file README");
        m.put("finnish.ai", "Venice.ai");
        m.put("free buff", "Freebuff");
        m.put("freebuf", "Freebuff");
        m.put("freepbx desktop", "Freebuff desktop");
        m.put("gateway teleran", "Gateway Telegram");
        m.put("golossariumnya", "glosariumnya");
        m.put("google collab", "Google Colab");
        m.put("groq atau whisper flow", "Granola atau Wispr Flow");
        m.put("groq atau wispr flow", "Granola atau Wispr Flow");
        m.put("halo fred", "Halo, bre");
        m.put("halo, fred", "Halo, bre");
        m.put("harness b", "harness Pi");
        m.put("hendryk", "Hendrick");
        m.put("hermas", "Hermes");
        m.put("hmw staff", "HMW Stuff");
        m.put("hmw.staff", "HMW Stuff");
        m.put("hmw.stuff", "HMW Stuff");
        m.put("hw staff", "HMW Stuff");
        m.put("ibu mona ita", "Ibu Moneyta");
        m.put("ibu moneita", "Ibu Moneyta");
        m.put("ibu moneta", "Ibu Moneyta");
        m.put("kacie", "Katsyaa");
        m.put("kacie ya", "Katsyaa");
        m.put("kael'thas", "Edlink");
        m.put("kaktus needle", "Cactus Needle");
        m.put("kapersky", "Katsyaa");
        m.put("karsia", "Katsyaa");
        m.put("kaspersky desktop", "Katsyaa Desktop");
        m.put("kasih gua part untuk", "kasih gua path untuk");
        m.put("kata excel", "Kata Axel");
        m.put("kata teh", "Kak Tata");
        m.put("katata", "Kak Tata");
        m.put("key ar", "QR");
        m.put("key ar-nya", "QR-nya");
        m.put("lap feri", "Latveria");
        m.put("lfm 3", "LFM3");
        m.put("link tree", "Lynk.id");
        m.put("linktree", "Lynk.id");
        m.put("live os", "LifeOS");
        m.put("mac down", "Markdown");
        m.put("mah hall", "Maruwahal");
        m.put("marwah hall", "Maruwahal");
        m.put("marwah hall hendrik", "Maruwahal Hendrick");
        m.put("marwah hall hendryk", "Maruwahal Hendrick");
        m.put("marwahlaendrik", "Maruwahal Hendrick");
        m.put("model speaker", "model picker");
        m.put("model speakernya", "model pickernya");
        m.put("moneita", "Moneyta");
        m.put("nano banana", "Nano Banana");
        m.put("nano banananya", "Nano Banana-nya");
        m.put("nemotron transcribe", "Nemotron Transcribe");
        m.put("ngikutin novel", "ngikutin Naufal");
        m.put("nicol", "Nicole");
        m.put("nighthawk router", "9router");
        m.put("nighthawk routernya", "9routernya");
        m.put("nine router", "9router");
        m.put("nine routernya", "9routernya");
        m.put("noval", "Naufal");
        m.put("nvidia pl", "NVIDIA Nemotron 3.5 Super VL");
        m.put("nvganim", "NVIDIA NIM");
        m.put("p harness", "Pi harness");
        m.put("p-harness", "Pi harness");
        m.put("p atau omp", "Pi atau OMP");
        m.put("pak haji kakakmu", "Kalau kamu");
        m.put("pakai tie", "pakai Pi");
        m.put("pcli", "Pi CLI");
        m.put("pemakaian traktir", "pemakaian terakhir");
        m.put("piharmas", "Pi harness");
        m.put("piharnas", "Pi harness");
        m.put("pilihan parameter", "billion parameter");
        m.put("pilihan parameternya", "billion parameternya");
        m.put("pro tolong", "Bro, tolong");
        m.put("psl", "BSL");
        m.put("punya novel", "punya Naufal");
        m.put("ram picketway", "RAM Pi Gateway");
        m.put("repoya", "reponya");
        m.put("retrieval augmented crap", "Retrieval-Augmented Generation");
        m.put("review show", "refusal");
        m.put("second brand", "Second Brain");
        m.put("sesi p", "sesi Pi");
        m.put("si b", "si Pi");
        m.put("sini call", "si Nicole");
        m.put("sinikolnya", "si Nicole-nya");
        m.put("smart english", "smart ingest");
        m.put("smart inges", "smart ingest");
        m.put("smart ingges", "smart ingest");
        m.put("sphtml", "SPA HTML");
        m.put("system cl tuh ctl", "sysctl");
        m.put("tanggapan layar", "tangkapan layar");
        m.put("telegram btech", "Telegram Pi-Tek");
        m.put("toll calling", "tool calling");
        m.put("trafik email", "draft email");
        m.put("untuk kata-kata sendiri", "untuk Kak Tata sendiri");
        m.put("whisper flow", "Wispr Flow");
        m.put("yang novel", "yang Naufal");
        DEFAULT_CORRECTIONS = Collections.unmodifiableMap(m);
    }

    public static String defaultGlossaryAsText() {
        StringBuilder sb = new StringBuilder();
        for (int i = 0; i < CORE_GLOSSARY.size(); i++) {
            if (i > 0) sb.append('\n');
            sb.append(CORE_GLOSSARY.get(i));
        }
        return sb.toString();
    }

    public static String defaultCorrectionsAsText() {
        StringBuilder sb = new StringBuilder();
        boolean first = true;
        for (Map.Entry<String, String> e : DEFAULT_CORRECTIONS.entrySet()) {
            if (!first) sb.append('\n');
            first = false;
            sb.append(e.getKey()).append(" -> ").append(e.getValue());
        }
        return sb.toString();
    }
}
