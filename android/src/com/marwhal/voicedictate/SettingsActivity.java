package com.marwhal.voicedictate;

import android.Manifest;
import android.app.Activity;
import android.content.ClipData;
import android.content.ClipboardManager;
import android.content.Context;
import android.content.Intent;
import android.content.pm.PackageManager;
import android.graphics.Color;
import android.graphics.Typeface;
import android.graphics.drawable.GradientDrawable;
import android.os.Bundle;
import android.provider.Settings;
import android.text.InputType;
import android.util.TypedValue;
import android.view.Gravity;
import android.view.View;
import android.view.ViewGroup;
import android.view.inputmethod.InputMethodInfo;
import android.view.inputmethod.InputMethodManager;
import android.widget.Button;
import android.widget.CheckBox;
import android.widget.CompoundButton;
import android.widget.EditText;
import android.widget.LinearLayout;
import android.widget.ScrollView;
import android.widget.Switch;
import android.widget.TextView;
import android.widget.Toast;

import java.util.List;

/** Clean native dark-mode setup & dictionary editor Activity for Voice Dictate. */
public final class SettingsActivity extends Activity {
    private static final int REQ_RECORD_AUDIO = 1001;
    private static final int COLOR_BG = 0xFF0F172A;
    private static final int COLOR_CARD = 0xFF1E293B;
    private static final int COLOR_INPUT = 0xFF0B1220;
    private static final int COLOR_ACCENT = 0xFF0284C7;
    private static final int COLOR_OK = 0xFF16A34A;
    private static final int COLOR_WARN = 0xFFD97706;
    private static final int COLOR_TEXT = 0xFFF8FAFC;
    private static final int COLOR_MUTED = 0xFF94A3B8;

    private PrefsStore prefs;
    private TextView statusBadge;
    private Button micPermBtn;
    private EditText apiKeyInput;
    private EditText primaryModelInput;
    private EditText fallbackModelInput;
    private Switch autoSwitchSw;
    private Switch autoRecordSw;
    private Switch copyClipSw;
    private Switch hapticSw;
    private EditText glossaryInput;
    private EditText correctionsInput;
    private LinearLayout historyBox;

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        prefs = new PrefsStore(this);

        ScrollView scroll = new ScrollView(this);
        scroll.setBackgroundColor(COLOR_BG);
        scroll.setFillViewport(true);

        LinearLayout root = new LinearLayout(this);
        root.setOrientation(LinearLayout.VERTICAL);
        root.setPadding(dp(16), dp(18), dp(16), dp(32));
        scroll.addView(root, new ViewGroup.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT));

        // --- Header ---
        TextView title = new TextView(this);
        title.setText("Voice Dictate · Gemini IME");
        title.setTextColor(COLOR_TEXT);
        title.setTextSize(TypedValue.COMPLEX_UNIT_SP, 22);
        title.setTypeface(Typeface.DEFAULT_BOLD);
        root.addView(title);

        TextView sub = new TextView(this);
        sub.setText("Dikte suara Indo–English ringan untuk semua aplikasi (Termux, WA, Chrome, dll.).");
        sub.setTextColor(COLOR_MUTED);
        sub.setTextSize(TypedValue.COMPLEX_UNIT_SP, 13);
        LinearLayout.LayoutParams subLp = matchWrap();
        subLp.topMargin = dp(4);
        subLp.bottomMargin = dp(14);
        root.addView(sub, subLp);

        // --- Card 1: Setup & Status ---
        LinearLayout setupCard = makeCard();
        root.addView(setupCard, cardLp());
        setupCard.addView(makeSectionTitle("1. Status & Aktivasi"));

        statusBadge = new TextView(this);
        statusBadge.setTextColor(COLOR_TEXT);
        statusBadge.setTextSize(TypedValue.COMPLEX_UNIT_SP, 13);
        LinearLayout.LayoutParams bLp = matchWrap();
        bLp.bottomMargin = dp(10);
        setupCard.addView(statusBadge, bLp);

        micPermBtn = makeBtn("Izinkan Mikrofon", COLOR_WARN);
        micPermBtn.setOnClickListener(new View.OnClickListener() {
            @Override
            public void onClick(View v) {
                requestPermissions(new String[]{Manifest.permission.RECORD_AUDIO}, REQ_RECORD_AUDIO);
            }
        });
        setupCard.addView(micPermBtn, btnLp());

        LinearLayout imeRow = new LinearLayout(this);
        imeRow.setOrientation(LinearLayout.HORIZONTAL);
        setupCard.addView(imeRow, matchWrap());

        Button enableImeBtn = makeBtn("Aktifkan Keyboard", COLOR_ACCENT);
        enableImeBtn.setOnClickListener(new View.OnClickListener() {
            @Override
            public void onClick(View v) {
                startActivity(new Intent(Settings.ACTION_INPUT_METHOD_SETTINGS));
            }
        });
        imeRow.addView(enableImeBtn, halfLp(0, dp(6)));

        Button pickImeBtn = makeBtn("Pilih Keyboard", 0xFF334155);
        pickImeBtn.setOnClickListener(new View.OnClickListener() {
            @Override
            public void onClick(View v) {
                InputMethodManager imm = (InputMethodManager) getSystemService(Context.INPUT_METHOD_SERVICE);
                if (imm != null) imm.showInputMethodPicker();
            }
        });
        imeRow.addView(pickImeBtn, halfLp(dp(6), 0));

        // --- Card 2: Sandbox Test Box ---
        LinearLayout testCard = makeCard();
        root.addView(testCard, cardLp());
        testCard.addView(makeSectionTitle("2. Kotak Uji Coba"));
        EditText testBox = makeMultilineInput("Tap di sini, lalu switch ke Voice Dictate (🌐) untuk tes dikte...", 3);
        testCard.addView(testBox, matchWrap());

        // --- Card 3: Gemini API & Behavior ---
        LinearLayout apiCard = makeCard();
        root.addView(apiCard, cardLp());
        apiCard.addView(makeSectionTitle("3. Gemini API & Perilaku"));

        apiCard.addView(makeFieldLabel("GEMINI_API_KEY (disimpan lokal di perangkat)"));
        apiKeyInput = makeSingleLineInput("AIza...", true);
        apiKeyInput.setText(prefs.getApiKey());
        apiCard.addView(apiKeyInput, inputLp());

        CheckBox showKeyCb = new CheckBox(this);
        showKeyCb.setText("Tampilkan API key");
        showKeyCb.setTextColor(COLOR_MUTED);
        showKeyCb.setOnCheckedChangeListener(new CompoundButton.OnCheckedChangeListener() {
            @Override
            public void onCheckedChanged(CompoundButton buttonView, boolean isChecked) {
                int pos = apiKeyInput.getSelectionEnd();
                apiKeyInput.setInputType(isChecked
                        ? (InputType.TYPE_CLASS_TEXT | InputType.TYPE_TEXT_VARIATION_VISIBLE_PASSWORD)
                        : (InputType.TYPE_CLASS_TEXT | InputType.TYPE_TEXT_VARIATION_PASSWORD));
                if (pos >= 0) apiKeyInput.setSelection(Math.min(pos, apiKeyInput.getText().length()));
            }
        });
        apiCard.addView(showKeyCb, matchWrap());

        apiCard.addView(makeFieldLabel("Primary Model"));
        primaryModelInput = makeSingleLineInput(DefaultDictionary.DEFAULT_PRIMARY_MODEL, false);
        primaryModelInput.setText(prefs.getPrimaryModel());
        apiCard.addView(primaryModelInput, inputLp());

        apiCard.addView(makeFieldLabel("Fallback Model (saat 429 / error)"));
        fallbackModelInput = makeSingleLineInput(DefaultDictionary.DEFAULT_FALLBACK_MODEL, false);
        fallbackModelInput.setText(prefs.getFallbackModel());
        apiCard.addView(fallbackModelInput, inputLp());

        autoSwitchSw = makeSwitch("Otomatis balik ke keyboard utama setelah paste", prefs.isAutoSwitchBack());
        apiCard.addView(autoSwitchSw, switchLp());

        autoRecordSw = makeSwitch("Otomatis mulai rekam saat Voice IME dibuka", prefs.isAutoRecordOnOpen());
        apiCard.addView(autoRecordSw, switchLp());

        copyClipSw = makeSwitch("Salin hasil ke clipboard juga (cadangan aman)", prefs.isCopyToClipboard());
        apiCard.addView(copyClipSw, switchLp());

        hapticSw = makeSwitch("Getar (haptic feedback)", prefs.isHapticEnabled());
        apiCard.addView(hapticSw, switchLp());

        LinearLayout saveRow = new LinearLayout(this);
        saveRow.setOrientation(LinearLayout.HORIZONTAL);
        apiCard.addView(saveRow, btnLp());

        Button saveApiBtn = makeBtn("Simpan Pengaturan", COLOR_OK);
        saveApiBtn.setOnClickListener(new View.OnClickListener() {
            @Override
            public void onClick(View v) {
                prefs.setApiKey(apiKeyInput.getText().toString());
                prefs.setPrimaryModel(primaryModelInput.getText().toString());
                prefs.setFallbackModel(fallbackModelInput.getText().toString());
                prefs.setAutoSwitchBack(autoSwitchSw.isChecked());
                prefs.setAutoRecordOnOpen(autoRecordSw.isChecked());
                prefs.setCopyToClipboard(copyClipSw.isChecked());
                prefs.setHapticEnabled(hapticSw.isChecked());
                refreshStatus();
                toast("Pengaturan disimpan!");
            }
        });
        saveRow.addView(saveApiBtn, halfLp(0, dp(6)));

        Button clearCdBtn = makeBtn("Reset Cooldown", 0xFF334155);
        clearCdBtn.setOnClickListener(new View.OnClickListener() {
            @Override
            public void onClick(View v) {
                prefs.clearCooldowns();
                refreshStatus();
                toast("Cooldown direset.");
            }
        });
        saveRow.addView(clearCdBtn, halfLp(dp(6), 0));

        // --- Card 4: Glossary & Corrections ---
        LinearLayout dictCard = makeCard();
        root.addView(dictCard, cardLp());
        dictCard.addView(makeSectionTitle("4. Kamus & Koreksi (Sinkron dari Linux)"));

        dictCard.addView(makeFieldLabel("Glossary (1 istilah per baris, maks 28 masuk prompt)"));
        glossaryInput = makeMultilineInput("Hermes\n9router\nHMW Stuff", 5);
        glossaryInput.setText(prefs.getGlossaryText());
        dictCard.addView(glossaryInput, inputLp());

        dictCard.addView(makeFieldLabel("Koreksi (format `salah -> benar` atau paste JSON dari corrections.json)"));
        correctionsInput = makeMultilineInput("linktree -> Lynk.id\nnine router -> 9router", 6);
        correctionsInput.setText(prefs.getCorrectionsText());
        dictCard.addView(correctionsInput, inputLp());

        LinearLayout dictRow = new LinearLayout(this);
        dictRow.setOrientation(LinearLayout.HORIZONTAL);
        dictCard.addView(dictRow, btnLp());

        Button saveDictBtn = makeBtn("Simpan Kamus", COLOR_ACCENT);
        saveDictBtn.setOnClickListener(new View.OnClickListener() {
            @Override
            public void onClick(View v) {
                prefs.setGlossaryText(glossaryInput.getText().toString());
                prefs.setCorrectionsText(correctionsInput.getText().toString());
                int gCount = prefs.getGlossaryList().size();
                int cCount = prefs.getCorrectionsMap().size();
                toast("Kamus disimpan (" + gCount + " istilah, " + cCount + " koreksi).");
            }
        });
        dictRow.addView(saveDictBtn, halfLp(0, dp(6)));

        Button resetDictBtn = makeBtn("Reset Default", 0xFF334155);
        resetDictBtn.setOnClickListener(new View.OnClickListener() {
            @Override
            public void onClick(View v) {
                prefs.resetDictionaryToDefaults();
                glossaryInput.setText(prefs.getGlossaryText());
                correctionsInput.setText(prefs.getCorrectionsText());
                toast("Kamus dikembalikan ke default.");
            }
        });
        dictRow.addView(resetDictBtn, halfLp(dp(6), 0));

        // --- Card 5: Recent History ---
        LinearLayout histCard = makeCard();
        root.addView(histCard, cardLp());
        histCard.addView(makeSectionTitle("5. Riwayat 10 Transkripsi Terakhir"));
        historyBox = new LinearLayout(this);
        historyBox.setOrientation(LinearLayout.VERTICAL);
        histCard.addView(historyBox, matchWrap());

        setContentView(scroll);
    }

    @Override
    protected void onResume() {
        super.onResume();
        refreshStatus();
        refreshHistory();
    }

    @Override
    public void onRequestPermissionsResult(int requestCode, String[] permissions, int[] grantResults) {
        super.onRequestPermissionsResult(requestCode, permissions, grantResults);
        if (requestCode == REQ_RECORD_AUDIO) {
            refreshStatus();
        }
    }

    private void refreshStatus() {
        boolean micOk = checkSelfPermission(Manifest.permission.RECORD_AUDIO) == PackageManager.PERMISSION_GRANTED;
        boolean imeOn = isImeEnabled();
        boolean keyOk = !prefs.getApiKey().isEmpty();
        long cd = prefs.getCooldownRemainingSec(prefs.getPrimaryModel());

        StringBuilder sb = new StringBuilder();
        sb.append(micOk ? "✓ Mikrofon: Diizinkan" : "✗ Mikrofon: Belum diizinkan").append('\n');
        sb.append(imeOn ? "✓ Keyboard IME: Aktif" : "✗ Keyboard IME: Belum diaktifkan").append('\n');
        sb.append(keyOk ? "✓ Gemini API Key: Terisi" : "✗ Gemini API Key: Kosong");
        if (cd > 0) {
            sb.append("\n⏳ Cooldown ").append(prefs.getPrimaryModel()).append(": ").append(cd).append(" detik");
        }
        statusBadge.setText(sb.toString());
        micPermBtn.setVisibility(micOk ? View.GONE : View.VISIBLE);
    }

    private boolean isImeEnabled() {
        InputMethodManager imm = (InputMethodManager) getSystemService(Context.INPUT_METHOD_SERVICE);
        if (imm == null) return false;
        String pkg = getPackageName();
        for (InputMethodInfo info : imm.getEnabledInputMethodList()) {
            if (pkg.equals(info.getPackageName())) return true;
        }
        return false;
    }

    private void refreshHistory() {
        historyBox.removeAllViews();
        List<String> items = prefs.getRecentHistoryTexts();
        if (items.isEmpty()) {
            TextView empty = new TextView(this);
            empty.setText("Belum ada riwayat transkripsi.");
            empty.setTextColor(COLOR_MUTED);
            empty.setTextSize(TypedValue.COMPLEX_UNIT_SP, 13);
            historyBox.addView(empty);
            return;
        }
        for (final String text : items) {
            LinearLayout row = new LinearLayout(this);
            row.setOrientation(LinearLayout.HORIZONTAL);
            row.setGravity(Gravity.CENTER_VERTICAL);
            row.setBackground(makeRounded(COLOR_INPUT, dp(10)));
            row.setPadding(dp(10), dp(8), dp(8), dp(8));

            TextView tv = new TextView(this);
            tv.setText(text);
            tv.setTextColor(COLOR_TEXT);
            tv.setTextSize(TypedValue.COMPLEX_UNIT_SP, 12);
            tv.setMaxLines(3);
            row.addView(tv, new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f));

            Button cp = makeBtn("Salin", 0xFF334155);
            cp.setTextSize(TypedValue.COMPLEX_UNIT_SP, 12);
            cp.setOnClickListener(new View.OnClickListener() {
                @Override
                public void onClick(View v) {
                    ClipboardManager cm = (ClipboardManager) getSystemService(Context.CLIPBOARD_SERVICE);
                    if (cm != null) {
                        cm.setPrimaryClip(ClipData.newPlainText("Voice Dictate", text));
                        toast("Disalin ke clipboard.");
                    }
                }
            });
            LinearLayout.LayoutParams cpLp = new LinearLayout.LayoutParams(dp(64), dp(34));
            cpLp.leftMargin = dp(8);
            row.addView(cp, cpLp);

            LinearLayout.LayoutParams rLp = matchWrap();
            rLp.bottomMargin = dp(8);
            historyBox.addView(row, rLp);
        }
    }

    private LinearLayout makeCard() {
        LinearLayout l = new LinearLayout(this);
        l.setOrientation(LinearLayout.VERTICAL);
        l.setBackground(makeRounded(COLOR_CARD, dp(14)));
        l.setPadding(dp(14), dp(14), dp(14), dp(14));
        return l;
    }

    private TextView makeSectionTitle(String text) {
        TextView tv = new TextView(this);
        tv.setText(text);
        tv.setTextColor(COLOR_TEXT);
        tv.setTextSize(TypedValue.COMPLEX_UNIT_SP, 15);
        tv.setTypeface(Typeface.DEFAULT_BOLD);
        LinearLayout.LayoutParams lp = matchWrap();
        lp.bottomMargin = dp(8);
        tv.setLayoutParams(lp);
        return tv;
    }

    private TextView makeFieldLabel(String text) {
        TextView tv = new TextView(this);
        tv.setText(text);
        tv.setTextColor(COLOR_MUTED);
        tv.setTextSize(TypedValue.COMPLEX_UNIT_SP, 12);
        LinearLayout.LayoutParams lp = matchWrap();
        lp.topMargin = dp(8);
        lp.bottomMargin = dp(4);
        tv.setLayoutParams(lp);
        return tv;
    }

    private EditText makeSingleLineInput(String hint, boolean password) {
        EditText et = new EditText(this);
        et.setHint(hint);
        et.setHintTextColor(0xFF64748B);
        et.setTextColor(COLOR_TEXT);
        et.setTextSize(TypedValue.COMPLEX_UNIT_SP, 14);
        et.setSingleLine(true);
        et.setInputType(password
                ? (InputType.TYPE_CLASS_TEXT | InputType.TYPE_TEXT_VARIATION_PASSWORD)
                : (InputType.TYPE_CLASS_TEXT | InputType.TYPE_TEXT_FLAG_NO_SUGGESTIONS));
        et.setBackground(makeRounded(COLOR_INPUT, dp(10)));
        et.setPadding(dp(12), dp(10), dp(12), dp(10));
        return et;
    }

    private EditText makeMultilineInput(String hint, int minLines) {
        EditText et = new EditText(this);
        et.setHint(hint);
        et.setHintTextColor(0xFF64748B);
        et.setTextColor(COLOR_TEXT);
        et.setTextSize(TypedValue.COMPLEX_UNIT_SP, 13);
        et.setGravity(Gravity.TOP | Gravity.START);
        et.setMinLines(minLines);
        et.setMaxLines(10);
        et.setInputType(InputType.TYPE_CLASS_TEXT | InputType.TYPE_TEXT_FLAG_MULTI_LINE | InputType.TYPE_TEXT_FLAG_NO_SUGGESTIONS);
        et.setBackground(makeRounded(COLOR_INPUT, dp(10)));
        et.setPadding(dp(12), dp(10), dp(12), dp(10));
        return et;
    }

    private Switch makeSwitch(String label, boolean checked) {
        Switch sw = new Switch(this);
        sw.setText(label);
        sw.setTextColor(COLOR_TEXT);
        sw.setTextSize(TypedValue.COMPLEX_UNIT_SP, 13);
        sw.setChecked(checked);
        return sw;
    }

    private Button makeBtn(String label, int color) {
        Button b = new Button(this);
        b.setText(label);
        b.setAllCaps(false);
        b.setTextColor(Color.WHITE);
        b.setTextSize(TypedValue.COMPLEX_UNIT_SP, 14);
        b.setTypeface(Typeface.DEFAULT_BOLD);
        b.setBackground(makeRounded(color, dp(12)));
        return b;
    }

    private GradientDrawable makeRounded(int color, int radiusPx) {
        GradientDrawable d = new GradientDrawable();
        d.setColor(color);
        d.setCornerRadius(radiusPx);
        return d;
    }

    private LinearLayout.LayoutParams matchWrap() {
        return new LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT);
    }

    private LinearLayout.LayoutParams cardLp() {
        LinearLayout.LayoutParams lp = matchWrap();
        lp.bottomMargin = dp(14);
        return lp;
    }

    private LinearLayout.LayoutParams inputLp() {
        LinearLayout.LayoutParams lp = matchWrap();
        lp.bottomMargin = dp(6);
        return lp;
    }

    private LinearLayout.LayoutParams switchLp() {
        LinearLayout.LayoutParams lp = matchWrap();
        lp.topMargin = dp(8);
        return lp;
    }

    private LinearLayout.LayoutParams btnLp() {
        LinearLayout.LayoutParams lp = new LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, dp(44));
        lp.topMargin = dp(10);
        return lp;
    }

    private LinearLayout.LayoutParams halfLp(int left, int right) {
        LinearLayout.LayoutParams lp = new LinearLayout.LayoutParams(0, dp(44), 1f);
        lp.leftMargin = left;
        lp.rightMargin = right;
        return lp;
    }

    private void toast(String msg) {
        Toast.makeText(this, msg, Toast.LENGTH_SHORT).show();
    }

    private int dp(int v) {
        return Math.round(TypedValue.applyDimension(
                TypedValue.COMPLEX_UNIT_DIP, v, getResources().getDisplayMetrics()));
    }
}
