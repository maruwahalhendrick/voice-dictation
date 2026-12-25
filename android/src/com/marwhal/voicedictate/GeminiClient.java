package com.marwhal.voicedictate;

import android.util.Base64;

import org.json.JSONArray;
import org.json.JSONObject;

import java.io.ByteArrayOutputStream;
import java.io.File;
import java.io.FileInputStream;
import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.net.HttpURLConnection;
import java.net.URL;
import java.nio.charset.StandardCharsets;
import java.util.List;
import java.util.Map;

/**
 * Pure HttpURLConnection Gemini REST client mirroring voice-dictation/transcriber.py:
 * primary gemini-3.5-transcribe (/v1beta/interactions) -> fallback gemini-3.5-flash-lite (:generateContent),
 * with 1x retry, HTTP 429 20-min cooldown, HTTP 5xx 5-min cooldown, and deterministic post-processing.
 */
public final class GeminiClient {
    private static final String API_BASE = "https://generativelanguage.googleapis.com/v1beta";
    private static final int CONNECT_TIMEOUT_MS = 15_000;
    private static final int READ_TIMEOUT_MS = 45_000;
    private static final long COOLDOWN_5XX_SEC = 300L;
    private static final long COOLDOWN_429_SEC = 1200L;

    public static final class Result {
        public final String text;
        public final String model;
        public final double elapsedSec;
        public final String fallbackNote;

        public Result(String text, String model, double elapsedSec, String fallbackNote) {
            this.text = text;
            this.model = model;
            this.elapsedSec = elapsedSec;
            this.fallbackNote = fallbackNote;
        }
    }

    public static Result transcribe(File wavFile, PrefsStore prefs, String contextHint) throws IOException {
        String apiKey = prefs.getApiKey();
        if (apiKey.isEmpty()) {
            throw new IOException("GEMINI_API_KEY belum diisi. Buka Settings Voice Dictate dulu.");
        }
        if (wavFile == null || !wavFile.isFile() || wavFile.length() < 64) {
            throw new IOException("File audio kosong atau tidak ditemukan.");
        }

        List<String> glossary = prefs.getGlossaryList();
        Map<String, String> corrections = prefs.getCorrectionsMap();
        String prompt = TextCleaner.buildPrompt(glossary, contextHint);
        String audioB64 = Base64.encodeToString(readAllBytes(wavFile), Base64.NO_WRAP);

        String primary = prefs.getPrimaryModel();
        String fallback = prefs.getFallbackModel();
        boolean hasFallback = !fallback.isEmpty() && !fallback.equals(primary);

        long t0 = System.nanoTime();
        String rawText;
        String usedModel;
        String fbNote = "";

        if (hasFallback && prefs.getCooldownRemainingSec(primary) > 0) {
            rawText = callModel(fallback, apiKey, audioB64, prompt);
            usedModel = fallback;
            fbNote = "cooldown";
        } else {
            try {
                rawText = callModel(primary, apiKey, audioB64, prompt);
                usedModel = primary;
            } catch (HttpStatusException ex) {
                if (!hasFallback) throw ex;
                if (ex.statusCode == 429) {
                    prefs.setModelCooldown(primary, COOLDOWN_429_SEC);
                    fbNote = "429->fallback";
                } else if (ex.statusCode >= 500) {
                    prefs.setModelCooldown(primary, COOLDOWN_5XX_SEC);
                    fbNote = ex.statusCode + "->fallback";
                } else {
                    fbNote = "err->fallback";
                }
                rawText = callModel(fallback, apiKey, audioB64, prompt);
                usedModel = fallback;
            } catch (IOException ex) {
                if (!hasFallback) throw ex;
                prefs.setModelCooldown(primary, COOLDOWN_5XX_SEC);
                fbNote = "net->fallback";
                rawText = callModel(fallback, apiKey, audioB64, prompt);
                usedModel = fallback;
            }
        }

        double elapsed = (System.nanoTime() - t0) / 1_000_000_000.0;
        String cleaned = TextCleaner.cleanTranscriptText(TextCleaner.cleanOutput(rawText));
        if (cleaned.isEmpty()) {
            throw new IOException("Hasil transkrip kosong (atau hanya filler).");
        }
        String finalText = TextCleaner.applyCorrections(cleaned, corrections);
        return new Result(finalText, usedModel, elapsed, fbNote);
    }

    private static String callModel(String model, String apiKey, String audioB64, String prompt) throws IOException {
        try {
            if (model.contains("transcribe")) {
                JSONObject audioPart = new JSONObject();
                audioPart.put("type", "audio");
                audioPart.put("mime_type", "audio/wav");
                audioPart.put("data", audioB64);

                JSONObject textPart = new JSONObject();
                textPart.put("type", "text");
                textPart.put("text", prompt);

                JSONArray input = new JSONArray();
                input.put(audioPart);
                input.put(textPart);

                JSONObject payload = new JSONObject();
                payload.put("model", model);
                payload.put("stream", false);
                payload.put("store", false);
                payload.put("input", input);

                String body = postJsonWithRetry(API_BASE + "/interactions", apiKey, payload.toString());
                return parseInteractionsResponse(body, model);
            } else {
                JSONObject inlineData = new JSONObject();
                inlineData.put("mime_type", "audio/wav");
                inlineData.put("data", audioB64);

                JSONObject audioPart = new JSONObject();
                audioPart.put("inline_data", inlineData);

                JSONObject textPart = new JSONObject();
                textPart.put("text", prompt);

                JSONArray parts = new JSONArray();
                parts.put(audioPart);
                parts.put(textPart);

                JSONObject userMsg = new JSONObject();
                userMsg.put("role", "user");
                userMsg.put("parts", parts);

                JSONArray contents = new JSONArray();
                contents.put(userMsg);

                JSONObject genCfg = new JSONObject();
                genCfg.put("temperature", 0);
                genCfg.put("maxOutputTokens", 1024);

                JSONObject payload = new JSONObject();
                payload.put("contents", contents);
                payload.put("generationConfig", genCfg);

                String url = API_BASE + "/models/" + model + ":generateContent";
                String body = postJsonWithRetry(url, apiKey, payload.toString());
                return parseGenerateContentResponse(body, model);
            }
        } catch (IOException e) {
            throw e;
        } catch (Exception e) {
            throw new IOException("Gagal membangun/membaca JSON Gemini: " + e.getMessage(), e);
        }
    }

    private static String postJsonWithRetry(String urlStr, String apiKey, String jsonBody) throws IOException {
        byte[] bodyBytes = jsonBody.getBytes(StandardCharsets.UTF_8);
        IOException lastEx = null;
        for (int attempt = 0; attempt < 2; attempt++) {
            HttpURLConnection conn = null;
            try {
                conn = (HttpURLConnection) new URL(urlStr).openConnection();
                conn.setRequestMethod("POST");
                conn.setConnectTimeout(CONNECT_TIMEOUT_MS);
                conn.setReadTimeout(READ_TIMEOUT_MS);
                conn.setDoOutput(true);
                conn.setRequestProperty("Content-Type", "application/json; charset=utf-8");
                conn.setRequestProperty("x-goog-api-key", apiKey);
                conn.setFixedLengthStreamingMode(bodyBytes.length);

                OutputStream os = conn.getOutputStream();
                os.write(bodyBytes);
                os.flush();
                os.close();

                int code = conn.getResponseCode();
                InputStream is = (code >= 200 && code < 300) ? conn.getInputStream() : conn.getErrorStream();
                String respBody = is != null ? new String(readStream(is), StandardCharsets.UTF_8) : "";

                if (code == 200) {
                    return respBody;
                }
                if ((code == 429 || code == 500 || code == 502 || code == 503 || code == 504) && attempt == 0) {
                    sleepQuiet(400);
                    continue;
                }
                String snippet = respBody.length() > 160 ? respBody.substring(0, 160) : respBody;
                throw new HttpStatusException(code, "Gemini HTTP " + code + ": " + snippet);
            } catch (HttpStatusException e) {
                throw e;
            } catch (IOException e) {
                lastEx = e;
                if (attempt == 0) {
                    sleepQuiet(400);
                    continue;
                }
                throw new IOException("Error jaringan: " + e.getMessage(), e);
            } finally {
                if (conn != null) conn.disconnect();
            }
        }
        throw lastEx != null ? lastEx : new IOException("Request Gemini gagal.");
    }

    private static String parseInteractionsResponse(String body, String model) throws Exception {
        JSONObject root = new JSONObject(body);
        StringBuilder sb = new StringBuilder();
        JSONArray steps = root.optJSONArray("steps");
        if (steps != null) {
            for (int i = 0; i < steps.length(); i++) {
                JSONObject st = steps.optJSONObject(i);
                JSONArray content = st != null ? st.optJSONArray("content") : null;
                if (content == null) continue;
                for (int j = 0; j < content.length(); j++) {
                    JSONObject item = content.optJSONObject(j);
                    if (item != null && "text".equals(item.optString("type"))) {
                        String t = item.optString("text", "");
                        if (!t.isEmpty()) {
                            if (sb.length() > 0) sb.append(' ');
                            sb.append(t);
                        }
                    }
                }
            }
        }
        if (sb.length() == 0) {
            JSONArray outputs = root.optJSONArray("outputs");
            if (outputs != null) {
                for (int i = 0; i < outputs.length(); i++) {
                    JSONObject o = outputs.optJSONObject(i);
                    String t = o != null ? o.optString("text", "") : "";
                    if (!t.isEmpty()) {
                        if (sb.length() > 0) sb.append(' ');
                        sb.append(t);
                    }
                }
            }
        }
        String out = sb.toString().trim();
        if (out.isEmpty()) {
            throw new IOException("Gemini (" + model + ") mengembalikan transkrip kosong.");
        }
        return out;
    }

    private static String parseGenerateContentResponse(String body, String model) throws Exception {
        JSONObject root = new JSONObject(body);
        StringBuilder sb = new StringBuilder();
        JSONArray cands = root.optJSONArray("candidates");
        if (cands != null) {
            for (int i = 0; i < cands.length(); i++) {
                JSONObject cand = cands.optJSONObject(i);
                JSONObject content = cand != null ? cand.optJSONObject("content") : null;
                JSONArray parts = content != null ? content.optJSONArray("parts") : null;
                if (parts == null) continue;
                for (int j = 0; j < parts.length(); j++) {
                    JSONObject p = parts.optJSONObject(j);
                    String t = p != null ? p.optString("text", "") : "";
                    if (!t.isEmpty()) {
                        if (sb.length() > 0) sb.append(' ');
                        sb.append(t);
                    }
                }
            }
        }
        String out = sb.toString().trim();
        if (out.isEmpty()) {
            throw new IOException("Gemini (" + model + ") mengembalikan transkrip kosong.");
        }
        return out;
    }

    private static byte[] readAllBytes(File file) throws IOException {
        FileInputStream fis = new FileInputStream(file);
        try {
            return readStream(fis);
        } finally {
            fis.close();
        }
    }

    private static byte[] readStream(InputStream is) throws IOException {
        ByteArrayOutputStream baos = new ByteArrayOutputStream();
        byte[] buf = new byte[8192];
        int n;
        while ((n = is.read(buf)) != -1) {
            baos.write(buf, 0, n);
        }
        return baos.toByteArray();
    }

    private static void sleepQuiet(long ms) {
        try {
            Thread.sleep(ms);
        } catch (InterruptedException ignored) {
            Thread.currentThread().interrupt();
        }
    }

    public static final class HttpStatusException extends IOException {
        public final int statusCode;

        public HttpStatusException(int statusCode, String message) {
            super(message);
            this.statusCode = statusCode;
        }
    }
}
