package com.marwhal.voicedictate;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.Comparator;
import java.util.HashMap;
import java.util.HashSet;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Set;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

/**
 * Pure Java port of voice-dictation prompt builder, deterministic filler/stutter cleaner,
 * and O(N) single-pass non-cascading correction engine. Zero android.* imports for easy JVM testing.
 */
public final class TextCleaner {
    private TextCleaner() {}

    private static final String EH_GUARD =
            "eh+(?!\\s*[,;:.]?\\s*(?:enggak|nggak|gak|bukan|batal|salah|tunggu)\\b)";
    private static final String FILLER_BODY =
            "(?:ee+|emm+|hmm+|hm+|mmm+|uh+|uhh+|um+|umm+|err+|ooh+|oh|anu|" + EH_GUARD + ")";

    private static final Pattern FILLER_RE = Pattern.compile(
            "(?<![-\\p{L}\\p{N}_])" + FILLER_BODY + "(?![-\\p{L}\\p{N}_])",
            Pattern.CASE_INSENSITIVE | Pattern.UNICODE_CHARACTER_CLASS);

    private static final Pattern MID_FILLER_COMMA_RE = Pattern.compile(
            "(?<=[^\\s,.!?;:])\\s+" + FILLER_BODY + "\\s*,\\s*",
            Pattern.CASE_INSENSITIVE | Pattern.UNICODE_CHARACTER_CLASS);

    private static final Pattern LEAD_E_FILLER_RE = Pattern.compile(
            "(?:^|(?<=[.!?]\\s))e\\s*,\\s*(?=[\\p{L}])",
            Pattern.CASE_INSENSITIVE | Pattern.UNICODE_CHARACTER_CLASS);

    private static final Pattern LEAD_FILLER_CAP_RE = Pattern.compile(
            "((?:^|[.!?]\\s+)(?:" + FILLER_BODY + "\\s*[,.;:!?]*\\s*)+)([a-z])",
            Pattern.CASE_INSENSITIVE | Pattern.UNICODE_CHARACTER_CLASS);

    private static final Pattern DUP_HYPHEN_RE = Pattern.compile(
            "(?<![-\\p{L}\\p{N}_])([\\p{L}]+-[\\p{L}]+)(?:(?:\\s+|,\\s+)\\1)+(?![-\\p{L}\\p{N}_])",
            Pattern.CASE_INSENSITIVE | Pattern.UNICODE_CHARACTER_CLASS);

    private static final Pattern DUP_PHRASE_RE = Pattern.compile(
            "(?<![-\\p{L}\\p{N}_])([\\p{L}]+(?:\\s+[\\p{L}]+){1,2})(?:(?:\\s+|,\\s+)\\1)+(?![-\\p{L}\\p{N}_])",
            Pattern.CASE_INSENSITIVE | Pattern.UNICODE_CHARACTER_CLASS);

    private static final Pattern DUP_WORD_RE = Pattern.compile(
            "(?<![-\\p{L}\\p{N}_])([\\p{L}]+)(?:(?:\\s+|,\\s+)\\1)+(?![-\\p{L}\\p{N}_])",
            Pattern.CASE_INSENSITIVE | Pattern.UNICODE_CHARACTER_CLASS);

    private static final Set<String> REDUPLICATION_ALLOWLIST = Collections.unmodifiableSet(
            new HashSet<>(Arrays.asList(
                    "masing", "hati", "tiba", "macam", "rata", "lain", "kira",
                    "bener", "benar", "pelan", "sama", "lama", "satu")));

    private static final Pattern DUP_PUNCT_RE = Pattern.compile("([.!?])\\s+[.!?]+(?=\\s|$)");
    private static final Pattern SPACE_BEFORE_PUNCT_RE = Pattern.compile("\\s+([,.!?;:](?![\\p{L}\\p{N}_]))");
    private static final Pattern MULTI_COMMA_RE = Pattern.compile("(?:,\\s*){2,}");
    private static final Pattern SENT_COMMA_RE = Pattern.compile("([.!?])\\s*,+\\s*");
    private static final Pattern COMMA_BEFORE_END_RE = Pattern.compile("\\s*[,;:]+\\s*([.!?])");
    private static final Pattern LEAD_ANY_PUNCT_RE = Pattern.compile("^\\s*[,.;:!?]+\\s*");
    private static final Pattern TRAIL_PUNCT_RE = Pattern.compile("\\s*[,;:]+\\s*$");
    private static final Pattern WS_RE = Pattern.compile("\\s+");
    private static final Pattern WORD_ONLY_RE = Pattern.compile("[\\p{L}\\p{N}_]+");
    private static final Pattern JSON_KV_RE = Pattern.compile("\"((?:\\\\.|[^\"\\\\])*)\"\\s*:\\s*\"((?:\\\\.|[^\"\\\\])*)\"");

    public static String buildPrompt(List<String> glossary, String contextHint) {
        StringBuilder g = new StringBuilder();
        if (glossary != null && !glossary.isEmpty()) {
            g.append(" Prefer these exact spellings when phonetically matched: ");
            int count = 0;
            for (String raw : glossary) {
                if (raw == null) continue;
                String t = raw.trim();
                if (t.isEmpty()) continue;
                if (count > 0) g.append(", ");
                g.append(t);
                count++;
                if (count >= 28) break;
            }
            if (count == 0) {
                g.setLength(0);
            } else {
                g.append('.');
            }
        }
        String c = (contextHint != null && !contextHint.trim().isEmpty())
                ? " Active app context (use ONLY to disambiguate names and technical terms, never copy unspoken text): "
                  + contextHint.trim() + "."
                : "";
        return "Transcribe ALL spoken words accurately in their original language "
                + "(Indonesian, English, or mixed Indonesian-English code-switching). "
                + "Do NOT omit any names, technical terms, acronyms, numbers, or phrases — "
                + "transcribe everything faithfully and let post-processing clean hesitation fillers. "
                + "Add natural punctuation and capitalization while preserving the speaker's exact casual tone and meaning."
                + g + c + " "
                + "Output ONLY the transcript text. Never answer questions, never add commentary, prefixes, quotes, or markdown.";
    }

    public static String cleanOutput(String text) {
        if (text == null) return "";
        String cur = text.trim();
        for (int i = 0; i < 8; i++) {
            String prev = cur;
            if (cur.startsWith("```") && cur.endsWith("```")) {
                String[] lines = cur.split("\\r?\\n", -1);
                if (lines.length >= 3) {
                    StringBuilder sb = new StringBuilder();
                    for (int j = 1; j < lines.length - 1; j++) {
                        if (j > 1) sb.append('\n');
                        sb.append(lines[j]);
                    }
                    cur = sb.toString().trim();
                }
            }
            if (cur.length() >= 2) {
                char first = cur.charAt(0);
                char last = cur.charAt(cur.length() - 1);
                if (first == last && (first == '"' || first == '\'')) {
                    cur = cur.substring(1, cur.length() - 1).trim();
                }
            }
            if (cur.equals(prev)) break;
        }
        return cur;
    }

    private static String tidyPunctuation(String text) {
        String cur = DUP_PUNCT_RE.matcher(text).replaceAll("$1");
        cur = SPACE_BEFORE_PUNCT_RE.matcher(cur).replaceAll("$1");
        cur = MULTI_COMMA_RE.matcher(cur).replaceAll(", ");
        cur = SENT_COMMA_RE.matcher(cur).replaceAll("$1 ");
        cur = DUP_PUNCT_RE.matcher(cur).replaceAll("$1");
        cur = COMMA_BEFORE_END_RE.matcher(cur).replaceAll("$1");
        cur = LEAD_ANY_PUNCT_RE.matcher(cur).replaceAll("");
        cur = TRAIL_PUNCT_RE.matcher(cur).replaceAll("");
        return WS_RE.matcher(cur).replaceAll(" ").trim();
    }

    public static String cleanTranscriptText(String text) {
        if (text == null || text.isEmpty()) return "";
        String trimmedLead = text.replaceFirst("^\\s+", "");
        boolean startedWithEComma = trimmedLead.length() >= 2
                && (trimmedLead.charAt(0) == 'e' || trimmedLead.charAt(0) == 'E')
                && trimmedLead.charAt(1) == ',';

        // Capitalize letter immediately following a leading/post-sentence filler
        Matcher capM = LEAD_FILLER_CAP_RE.matcher(text);
        StringBuffer capBuf = new StringBuffer();
        while (capM.find()) {
            capM.appendReplacement(capBuf, Matcher.quoteReplacement(
                    capM.group(1) + capM.group(2).toUpperCase(Locale.ROOT)));
        }
        capM.appendTail(capBuf);
        String cur = capBuf.toString();

        cur = LEAD_E_FILLER_RE.matcher(cur).replaceAll("");
        cur = MID_FILLER_COMMA_RE.matcher(cur).replaceAll(" ");
        cur = FILLER_RE.matcher(cur).replaceAll(" ");
        cur = tidyPunctuation(cur);
        if (startedWithEComma && !cur.isEmpty() && Character.isLetter(cur.charAt(0))) {
            cur = Character.toUpperCase(cur.charAt(0)) + cur.substring(1);
        }

        cur = DUP_HYPHEN_RE.matcher(cur).replaceAll("$1");
        cur = DUP_PHRASE_RE.matcher(cur).replaceAll("$1");

        Matcher dupM = DUP_WORD_RE.matcher(cur);
        StringBuffer dupBuf = new StringBuffer();
        while (dupM.find()) {
            String word = dupM.group(1);
            String repl = REDUPLICATION_ALLOWLIST.contains(word.toLowerCase(Locale.ROOT))
                    ? dupM.group(0)
                    : word;
            dupM.appendReplacement(dupBuf, Matcher.quoteReplacement(repl));
        }
        dupM.appendTail(dupBuf);
        return tidyPunctuation(dupBuf.toString());
    }

    public static String applyCorrections(String text, Map<String, String> corrections) {
        if (text == null || text.isEmpty() || corrections == null || corrections.isEmpty()) {
            return text == null ? "" : text;
        }
        List<Map.Entry<String, String>> entries = new ArrayList<>();
        for (Map.Entry<String, String> e : corrections.entrySet()) {
            if (e.getKey() != null && !e.getKey().trim().isEmpty() && e.getValue() != null) {
                entries.add(e);
            }
        }
        if (entries.isEmpty()) return text;

        Collections.sort(entries, new Comparator<Map.Entry<String, String>>() {
            @Override
            public int compare(Map.Entry<String, String> a, Map.Entry<String, String> b) {
                int cmp = Integer.compare(b.getKey().length(), a.getKey().length());
                if (cmp != 0) return cmp;
                return a.getKey().toLowerCase(Locale.ROOT).compareTo(b.getKey().toLowerCase(Locale.ROOT));
            }
        });

        Map<String, String> lookup = new HashMap<>();
        List<String> multiAlts = new ArrayList<>();
        for (Map.Entry<String, String> e : entries) {
            String wrong = e.getKey().trim();
            String low = wrong.toLowerCase(Locale.ROOT);
            if (lookup.containsKey(low)) continue;
            lookup.put(low, e.getValue().trim());
            if (!WORD_ONLY_RE.matcher(wrong).matches()) {
                multiAlts.add(Pattern.quote(wrong));
            }
        }

        Pattern pat;
        if (!multiAlts.isEmpty()) {
            StringBuilder sb = new StringBuilder("(?<![\\p{L}\\p{N}_])(?:");
            for (int i = 0; i < multiAlts.size(); i++) {
                if (i > 0) sb.append('|');
                sb.append(multiAlts.get(i));
            }
            sb.append(")(?![\\p{L}\\p{N}_])|[\\p{L}\\p{N}_]+");
            pat = Pattern.compile(sb.toString(), Pattern.CASE_INSENSITIVE | Pattern.UNICODE_CHARACTER_CLASS);
        } else {
            pat = WORD_ONLY_RE;
        }

        Matcher m = pat.matcher(text);
        StringBuffer out = new StringBuffer();
        while (m.find()) {
            String tok = m.group(0);
            String repl = lookup.get(tok.toLowerCase(Locale.ROOT));
            m.appendReplacement(out, Matcher.quoteReplacement(repl != null ? repl : tok));
        }
        m.appendTail(out);
        return out.toString();
    }

    public static List<String> parseGlossaryText(String raw) {
        List<String> out = new ArrayList<>();
        if (raw == null || raw.trim().isEmpty()) return out;
        Set<String> seen = new HashSet<>();
        for (String line : raw.split("\\r?\\n")) {
            String t = line.trim();
            if (t.isEmpty() || t.startsWith("#")) continue;
            String k = t.toLowerCase(Locale.ROOT);
            if (seen.add(k)) out.add(t);
        }
        return out;
    }

    /** Parses either `wrong -> right` lines OR a JSON object `{ "wrong": "right" }` pasted from Linux. */
    public static Map<String, String> parseCorrectionsText(String raw) {
        LinkedHashMap<String, String> out = new LinkedHashMap<>();
        if (raw == null || raw.trim().isEmpty()) return out;
        String trimmed = raw.trim();
        if (trimmed.startsWith("{")) {
            Matcher m = JSON_KV_RE.matcher(trimmed);
            while (m.find()) {
                String k = unescapeJson(m.group(1)).trim();
                String v = unescapeJson(m.group(2)).trim();
                if (!k.isEmpty() && !v.isEmpty()) out.put(k, v);
            }
            return out;
        }
        for (String line : raw.split("\\r?\\n")) {
            String t = line.trim();
            if (t.isEmpty() || t.startsWith("#")) continue;
            int idx = t.indexOf("->");
            if (idx < 0) idx = t.indexOf('=');
            if (idx <= 0) continue;
            String k = t.substring(0, idx).trim();
            String v = t.substring(idx + (t.charAt(idx) == '-' ? 2 : 1)).trim();
            if (!k.isEmpty() && !v.isEmpty()) out.put(k, v);
        }
        return out;
    }

    private static String unescapeJson(String s) {
        return s.replace("\\\"", "\"").replace("\\\\", "\\");
    }
}
