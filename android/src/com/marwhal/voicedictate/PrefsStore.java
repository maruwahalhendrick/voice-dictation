package com.marwhal.voicedictate;

import android.content.Context;
import android.content.SharedPreferences;

import org.json.JSONArray;
import org.json.JSONObject;

import java.util.ArrayList;
import java.util.List;
import java.util.Map;

/** Private SharedPreferences persistence for API key, models, dictionary, cooldowns, and last 10 history items. */
public final class PrefsStore {
    private static final String PREFS_NAME = "voice_dictate_prefs";
    private static final String KEY_API_KEY = "gemini_api_key";
    private static final String KEY_PRIMARY_MODEL = "primary_model";
    private static final String KEY_FALLBACK_MODEL = "fallback_model";
    private static final String KEY_AUTO_SWITCH = "auto_switch_back";
    private static final String KEY_AUTO_RECORD = "auto_record_on_open";
    private static final String KEY_COPY_CLIPBOARD = "copy_to_clipboard";
    private static final String KEY_HAPTIC = "haptic_feedback";
    private static final String KEY_GLOSSARY = "glossary_text";
    private static final String KEY_CORRECTIONS = "corrections_text";
    private static final String KEY_COOLDOWNS = "model_cooldowns_json";
    private static final String KEY_HISTORY = "history_json";
    private static final int MAX_HISTORY = 10;

    private final SharedPreferences sp;

    public PrefsStore(Context ctx) {
        this.sp = ctx.getApplicationContext().getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE);
    }

    public String getApiKey() {
        return sp.getString(KEY_API_KEY, "").trim();
    }

    public void setApiKey(String key) {
        sp.edit().putString(KEY_API_KEY, key == null ? "" : key.trim()).apply();
    }

    public String getPrimaryModel() {
        String v = sp.getString(KEY_PRIMARY_MODEL, DefaultDictionary.DEFAULT_PRIMARY_MODEL).trim();
        return v.isEmpty() ? DefaultDictionary.DEFAULT_PRIMARY_MODEL : v;
    }

    public void setPrimaryModel(String model) {
        sp.edit().putString(KEY_PRIMARY_MODEL, model == null ? "" : model.trim()).apply();
    }

    public String getFallbackModel() {
        String v = sp.getString(KEY_FALLBACK_MODEL, DefaultDictionary.DEFAULT_FALLBACK_MODEL).trim();
        return v.isEmpty() ? DefaultDictionary.DEFAULT_FALLBACK_MODEL : v;
    }

    public void setFallbackModel(String model) {
        sp.edit().putString(KEY_FALLBACK_MODEL, model == null ? "" : model.trim()).apply();
    }

    public boolean isAutoSwitchBack() {
        return sp.getBoolean(KEY_AUTO_SWITCH, true);
    }

    public void setAutoSwitchBack(boolean v) {
        sp.edit().putBoolean(KEY_AUTO_SWITCH, v).apply();
    }

    public boolean isAutoRecordOnOpen() {
        return sp.getBoolean(KEY_AUTO_RECORD, false);
    }

    public void setAutoRecordOnOpen(boolean v) {
        sp.edit().putBoolean(KEY_AUTO_RECORD, v).apply();
    }

    public boolean isCopyToClipboard() {
        return sp.getBoolean(KEY_COPY_CLIPBOARD, true);
    }

    public void setCopyToClipboard(boolean v) {
        sp.edit().putBoolean(KEY_COPY_CLIPBOARD, v).apply();
    }

    public boolean isHapticEnabled() {
        return sp.getBoolean(KEY_HAPTIC, true);
    }

    public void setHapticEnabled(boolean v) {
        sp.edit().putBoolean(KEY_HAPTIC, v).apply();
    }

    public String getGlossaryText() {
        if (!sp.contains(KEY_GLOSSARY)) {
            return DefaultDictionary.defaultGlossaryAsText();
        }
        return sp.getString(KEY_GLOSSARY, "");
    }

    public void setGlossaryText(String raw) {
        sp.edit().putString(KEY_GLOSSARY, raw == null ? "" : raw).apply();
    }

    public List<String> getGlossaryList() {
        return TextCleaner.parseGlossaryText(getGlossaryText());
    }

    public String getCorrectionsText() {
        if (!sp.contains(KEY_CORRECTIONS)) {
            return DefaultDictionary.defaultCorrectionsAsText();
        }
        return sp.getString(KEY_CORRECTIONS, "");
    }

    public void setCorrectionsText(String raw) {
        sp.edit().putString(KEY_CORRECTIONS, raw == null ? "" : raw).apply();
    }

    public Map<String, String> getCorrectionsMap() {
        return TextCleaner.parseCorrectionsText(getCorrectionsText());
    }

    public void resetDictionaryToDefaults() {
        sp.edit()
                .putString(KEY_GLOSSARY, DefaultDictionary.defaultGlossaryAsText())
                .putString(KEY_CORRECTIONS, DefaultDictionary.defaultCorrectionsAsText())
                .apply();
    }

    public long getCooldownRemainingSec(String model) {
        try {
            JSONObject obj = new JSONObject(sp.getString(KEY_COOLDOWNS, "{}"));
            long untilMs = obj.optLong(model, 0L);
            long rem = (untilMs - System.currentTimeMillis()) / 1000L;
            return Math.max(0L, rem);
        } catch (Exception e) {
            return 0L;
        }
    }

    public void setModelCooldown(String model, long seconds) {
        try {
            JSONObject obj = new JSONObject(sp.getString(KEY_COOLDOWNS, "{}"));
            obj.put(model, System.currentTimeMillis() + seconds * 1000L);
            sp.edit().putString(KEY_COOLDOWNS, obj.toString()).apply();
        } catch (Exception ignored) {
        }
    }

    public void clearCooldowns() {
        sp.edit().remove(KEY_COOLDOWNS).apply();
    }

    public void appendHistory(String text, String model, double elapsedSec) {
        if (text == null || text.trim().isEmpty()) return;
        try {
            JSONArray arr = new JSONArray(sp.getString(KEY_HISTORY, "[]"));
            JSONObject item = new JSONObject();
            item.put("ts", System.currentTimeMillis());
            item.put("model", model);
            item.put("elapsed", Math.round(elapsedSec * 10.0) / 10.0);
            item.put("text", text);
            JSONArray next = new JSONArray();
            next.put(item);
            for (int i = 0; i < arr.length() && next.length() < MAX_HISTORY; i++) {
                next.put(arr.get(i));
            }
            sp.edit().putString(KEY_HISTORY, next.toString()).apply();
        } catch (Exception ignored) {
        }
    }

    public List<String> getRecentHistoryTexts() {
        List<String> out = new ArrayList<>();
        try {
            JSONArray arr = new JSONArray(sp.getString(KEY_HISTORY, "[]"));
            for (int i = 0; i < arr.length(); i++) {
                JSONObject item = arr.optJSONObject(i);
                if (item != null) {
                    String t = item.optString("text", "");
                    if (!t.isEmpty()) out.add(t);
                }
            }
        } catch (Exception ignored) {
        }
        return out;
    }

    public String getLastTranscript() {
        List<String> h = getRecentHistoryTexts();
        return h.isEmpty() ? "" : h.get(0);
    }
}
