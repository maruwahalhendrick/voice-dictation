package com.marwhal.voicedictate;

import android.Manifest;
import android.content.ClipData;
import android.content.ClipboardManager;
import android.content.Context;
import android.content.Intent;
import android.content.pm.PackageManager;
import android.graphics.Color;
import android.graphics.Typeface;
import android.graphics.drawable.GradientDrawable;
import android.inputmethodservice.InputMethodService;
import android.os.Build;
import android.os.Handler;
import android.os.IBinder;
import android.os.Looper;
import android.os.VibrationEffect;
import android.os.Vibrator;
import android.text.TextUtils;
import android.util.TypedValue;
import android.view.Gravity;
import android.view.KeyEvent;
import android.view.View;
import android.view.ViewGroup;
import android.view.inputmethod.EditorInfo;
import android.view.inputmethod.InputConnection;
import android.view.inputmethod.InputMethodManager;
import android.widget.Button;
import android.widget.FrameLayout;
import android.widget.LinearLayout;
import android.widget.ProgressBar;
import android.widget.TextView;

import java.io.File;
import java.util.Locale;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;

/**
 * Lightweight zero-bloat Voice-Only IME for Android phone & tablet (works in Termux, Chrome, WA, etc.).
 */
public final class VoiceDictateIME extends InputMethodService {
    private static final int COLOR_BG = 0xFF0F172A;
    private static final int COLOR_SURFACE = 0xFF1E293B;
    private static final int COLOR_IDLE = 0xFF0284C7;
    private static final int COLOR_REC = 0xFFDC2626;
    private static final int COLOR_BUSY = 0xFF334155;
    private static final int COLOR_TEXT = 0xFFF8FAFC;
    private static final int COLOR_MUTED = 0xFF94A3B8;

    private PrefsStore prefs;
    private WavRecorder recorder;
    private ExecutorService executor;
    private Handler mainHandler;

    private TextView statusView;
    private TextView previewView;
    private ProgressBar levelBar;
    private Button recordBtn;
    private Button cancelBtn;
    private Button retryBtn;
    private Button pasteLastBtn;

    private volatile boolean processing = false;
    private String currentAppHint = "";

    @Override
    public void onCreate() {
        super.onCreate();
        prefs = new PrefsStore(this);
        recorder = new WavRecorder(getCacheDir());
        executor = Executors.newSingleThreadExecutor();
        mainHandler = new Handler(Looper.getMainLooper());
    }

    @Override
    public void onDestroy() {
        super.onDestroy();
        if (recorder != null) recorder.cancel();
        if (executor != null) executor.shutdownNow();
    }

    @Override
    public View onCreateInputView() {
        FrameLayout outer = new FrameLayout(this);
        outer.setBackgroundColor(COLOR_BG);
        outer.setPadding(dp(12), dp(10), dp(12), dp(14));

        LinearLayout panel = new LinearLayout(this);
        panel.setOrientation(LinearLayout.VERTICAL);
        FrameLayout.LayoutParams panelLp = new FrameLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT);
        panelLp.gravity = Gravity.CENTER_HORIZONTAL;
        outer.addView(panel, panelLp);

        // --- Top Bar: status + Backspace + Enter + Settings ---
        LinearLayout topBar = new LinearLayout(this);
        topBar.setOrientation(LinearLayout.HORIZONTAL);
        topBar.setGravity(Gravity.CENTER_VERTICAL);
        panel.addView(topBar, new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT));

        statusView = new TextView(this);
        statusView.setTextColor(COLOR_TEXT);
        statusView.setTextSize(TypedValue.COMPLEX_UNIT_SP, 13);
        statusView.setTypeface(Typeface.DEFAULT_BOLD);
        statusView.setSingleLine(true);
        statusView.setEllipsize(TextUtils.TruncateAt.END);
        LinearLayout.LayoutParams stLp = new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f);
        stLp.rightMargin = dp(8);
        topBar.addView(statusView, stLp);

        Button bsBtn = makeSmallButton("⌫", COLOR_SURFACE);
        bsBtn.setOnClickListener(new View.OnClickListener() {
            @Override
            public void onClick(View v) {
                sendDownUpKeyEvents(KeyEvent.KEYCODE_DEL);
            }
        });
        topBar.addView(bsBtn, smallBtnLp());

        Button enterBtn = makeSmallButton("↵", COLOR_SURFACE);
        enterBtn.setOnClickListener(new View.OnClickListener() {
            @Override
            public void onClick(View v) {
                sendDownUpKeyEvents(KeyEvent.KEYCODE_ENTER);
            }
        });
        topBar.addView(enterBtn, smallBtnLp());

        Button gearBtn = makeSmallButton("⚙", COLOR_SURFACE);
        gearBtn.setOnClickListener(new View.OnClickListener() {
            @Override
            public void onClick(View v) {
                openSettings();
            }
        });
        topBar.addView(gearBtn, smallBtnLp());

        // --- Live Audio Level Bar ---
        levelBar = new ProgressBar(this, null, android.R.attr.progressBarStyleHorizontal);
        levelBar.setMax(100);
        levelBar.setProgress(0);
        LinearLayout.LayoutParams barLp = new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, dp(6));
        barLp.topMargin = dp(8);
        barLp.bottomMargin = dp(8);
        panel.addView(levelBar, barLp);

        // --- Main Record / Stop Button ---
        recordBtn = new Button(this);
        recordBtn.setAllCaps(false);
        recordBtn.setTextColor(Color.WHITE);
        recordBtn.setTextSize(TypedValue.COMPLEX_UNIT_SP, 16);
        recordBtn.setTypeface(Typeface.DEFAULT_BOLD);
        recordBtn.setBackground(makeRounded(COLOR_IDLE, dp(16)));
        recordBtn.setOnClickListener(new View.OnClickListener() {
            @Override
            public void onClick(View v) {
                onRecordButtonTapped();
            }
        });
        LinearLayout.LayoutParams recLp = new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, dp(56));
        panel.addView(recordBtn, recLp);

        // --- Preview / Hint Line ---
        previewView = new TextView(this);
        previewView.setTextColor(COLOR_MUTED);
        previewView.setTextSize(TypedValue.COMPLEX_UNIT_SP, 12);
        previewView.setSingleLine(true);
        previewView.setEllipsize(TextUtils.TruncateAt.END);
        previewView.setGravity(Gravity.CENTER_HORIZONTAL);
        LinearLayout.LayoutParams pvLp = new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT);
        pvLp.topMargin = dp(6);
        pvLp.bottomMargin = dp(8);
        panel.addView(previewView, pvLp);

        // --- Bottom Actions: Switch Keyboard | Cancel / Retry | Paste Last ---
        LinearLayout bottomBar = new LinearLayout(this);
        bottomBar.setOrientation(LinearLayout.HORIZONTAL);
        bottomBar.setGravity(Gravity.CENTER_VERTICAL);
        panel.addView(bottomBar, new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT));

        Button switchBtn = makeActionButton("🌐 Keyboard", COLOR_SURFACE);
        switchBtn.setOnClickListener(new View.OnClickListener() {
            @Override
            public void onClick(View v) {
                switchKeyboard(false);
            }
        });
        switchBtn.setOnLongClickListener(new View.OnLongClickListener() {
            @Override
            public boolean onLongClick(View v) {
                switchKeyboard(true);
                return true;
            }
        });
        bottomBar.addView(switchBtn, flexBtnLp(0, dp(6)));

        cancelBtn = makeActionButton("✕ Batal", 0xFF7F1D1D);
        cancelBtn.setVisibility(View.GONE);
        cancelBtn.setOnClickListener(new View.OnClickListener() {
            @Override
            public void onClick(View v) {
                cancelRecording();
            }
        });
        bottomBar.addView(cancelBtn, flexBtnLp(0, dp(6)));

        retryBtn = makeActionButton("↻ Retry", COLOR_SURFACE);
        retryBtn.setOnClickListener(new View.OnClickListener() {
            @Override
            public void onClick(View v) {
                retryLastAudio();
            }
        });
        bottomBar.addView(retryBtn, flexBtnLp(0, dp(6)));

        pasteLastBtn = makeActionButton("📋 Paste", COLOR_SURFACE);
        pasteLastBtn.setOnClickListener(new View.OnClickListener() {
            @Override
            public void onClick(View v) {
                String last = prefs.getLastTranscript();
                if (!last.isEmpty()) {
                    commitTranscript(last);
                    previewView.setText("Dipaste ulang: " + last);
                } else {
                    previewView.setText("Belum ada riwayat transkripsi.");
                }
            }
        });
        bottomBar.addView(pasteLastBtn, flexBtnLp(0, 0));

        refreshIdleUi("Siap rekam");
        return outer;
    }

    @Override
    public void onStartInputView(EditorInfo info, boolean restarting) {
        super.onStartInputView(info, restarting);
        String pkg = (info != null && info.packageName != null) ? info.packageName : "";
        currentAppHint = pkg.isEmpty() ? "" : ("App: " + pkg);
        if (!recorder.isRecording() && !processing) {
            if (!hasMicPermission()) {
                refreshIdleUi("Izin mikrofon belum aktif — tap ⚙");
            } else if (prefs.getApiKey().isEmpty()) {
                refreshIdleUi("GEMINI_API_KEY belum diisi — tap ⚙");
            } else {
                refreshIdleUi("Siap rekam");
                if (prefs.isAutoRecordOnOpen()) {
                    startRecording();
                }
            }
        }
    }

    @Override
    public void onFinishInputView(boolean finishingInput) {
        super.onFinishInputView(finishingInput);
        if (recorder != null && recorder.isRecording()) {
            recorder.cancel();
            refreshIdleUi("Rekaman dibatalkan");
        }
    }

    private void onRecordButtonTapped() {
        if (processing) return;
        if (recorder.isRecording()) {
            stopAndTranscribe();
        } else {
            startRecording();
        }
    }

    private void startRecording() {
        if (!hasMicPermission()) {
            refreshIdleUi("Izin mikrofon belum aktif — membuka Settings...");
            openSettings();
            return;
        }
        if (prefs.getApiKey().isEmpty()) {
            refreshIdleUi("Isi GEMINI_API_KEY dulu di Settings...");
            openSettings();
            return;
        }
        try {
            vibrate(25);
            recorder.start(new WavRecorder.LevelListener() {
                @Override
                public void onProgress(final float normalizedRms, final long elapsedMs) {
                    mainHandler.post(new Runnable() {
                        @Override
                        public void run() {
                            if (!recorder.isRecording()) return;
                            levelBar.setProgress(Math.round(normalizedRms * 100f));
                            long sec = elapsedMs / 1000L;
                            statusView.setText(String.format(Locale.US, "● Merekam %d:%02d", sec / 60, sec % 60));
                        }
                    });
                }

                @Override
                public void onMaxDurationReached() {
                    mainHandler.post(new Runnable() {
                        @Override
                        public void run() {
                            stopAndTranscribe();
                        }
                    });
                }
            });
            statusView.setText("● Merekam 0:00");
            recordBtn.setText("⏹  Selesai & Transkrip");
            recordBtn.setBackground(makeRounded(COLOR_REC, dp(16)));
            previewView.setText("Bicara santai Indo/English... tap lagi untuk selesai");
            cancelBtn.setVisibility(View.VISIBLE);
            retryBtn.setVisibility(View.GONE);
        } catch (Exception e) {
            refreshIdleUi("Gagal rekam: " + e.getMessage());
        }
    }

    private void cancelRecording() {
        recorder.cancel();
        vibrate(15);
        refreshIdleUi("Rekaman dibatalkan");
    }

    private void stopAndTranscribe() {
        vibrate(20);
        cancelBtn.setVisibility(View.GONE);
        levelBar.setProgress(0);
        try {
            WavRecorder.StopResult stop = recorder.stop();
            runTranscription(stop.wavFile, stop.durationSec);
        } catch (Exception e) {
            refreshIdleUi(e.getMessage());
        }
    }

    private void retryLastAudio() {
        if (processing || recorder.isRecording()) return;
        File last = recorder.getLastAudioFile();
        if (!last.isFile() || last.length() < 64) {
            previewView.setText("Belum ada rekaman terakhir untuk di-retry.");
            return;
        }
        runTranscription(last, 0.0);
    }

    private void runTranscription(final File wavFile, final double audioDurSec) {
        processing = true;
        statusView.setText(audioDurSec > 0
                ? String.format(Locale.US, "Memproses (%.1fs audio)...", audioDurSec)
                : "Memproses ulang audio...");
        recordBtn.setText("⏳  Memproses...");
        recordBtn.setBackground(makeRounded(COLOR_BUSY, dp(16)));
        recordBtn.setEnabled(false);
        retryBtn.setVisibility(View.GONE);
        previewView.setText("Mengirim ke Gemini API...");

        final String hint = currentAppHint;
        executor.execute(new Runnable() {
            @Override
            public void run() {
                try {
                    final GeminiClient.Result res = GeminiClient.transcribe(wavFile, prefs, hint);
                    prefs.appendHistory(res.text, res.model, res.elapsedSec);
                    mainHandler.post(new Runnable() {
                        @Override
                        public void run() {
                            processing = false;
                            recordBtn.setEnabled(true);
                            boolean committed = commitTranscript(res.text);
                            if (prefs.isCopyToClipboard()) {
                                copyToClipboard(res.text);
                            }
                            vibrate(35);
                            String shortModel = res.model.replace("gemini-3.5-", "g3.5-");
                            String fb = res.fallbackNote.isEmpty() ? "" : (" · " + res.fallbackNote);
                            refreshIdleUi(String.format(Locale.US, "✓ %.1fs · %s%s", res.elapsedSec, shortModel, fb));
                            previewView.setText(res.text);
                            if (committed && prefs.isAutoSwitchBack()) {
                                mainHandler.postDelayed(new Runnable() {
                                    @Override
                                    public void run() {
                                        if (!recorder.isRecording() && !processing) {
                                            switchKeyboard(false);
                                        }
                                    }
                                }, 180L);
                            }
                        }
                    });
                } catch (final Exception ex) {
                    mainHandler.post(new Runnable() {
                        @Override
                        public void run() {
                            processing = false;
                            recordBtn.setEnabled(true);
                            vibrate(60);
                            refreshIdleUi("⚠ Gagal — tap ↻ Retry");
                            previewView.setText(ex.getMessage() != null ? ex.getMessage() : "Error tidak diketahui");
                        }
                    });
                }
            }
        });
    }

    private boolean commitTranscript(String text) {
        InputConnection ic = getCurrentInputConnection();
        if (ic == null) return false;
        return ic.commitText(text, 1);
    }

    private void copyToClipboard(String text) {
        try {
            ClipboardManager cm = (ClipboardManager) getSystemService(Context.CLIPBOARD_SERVICE);
            if (cm != null) {
                cm.setPrimaryClip(ClipData.newPlainText("Voice Dictate", text));
            }
        } catch (Exception ignored) {
        }
    }

    private void switchKeyboard(boolean forcePicker) {
        if (!forcePicker) {
            if (Build.VERSION.SDK_INT >= 28) {
                if (switchToPreviousInputMethod()) return;
            } else {
                InputMethodManager imm = (InputMethodManager) getSystemService(Context.INPUT_METHOD_SERVICE);
                IBinder token = getWindow() != null && getWindow().getWindow() != null
                        ? getWindow().getWindow().getAttributes().token : null;
                if (imm != null && token != null && imm.switchToLastInputMethod(token)) return;
            }
        }
        InputMethodManager imm = (InputMethodManager) getSystemService(Context.INPUT_METHOD_SERVICE);
        if (imm != null) imm.showInputMethodPicker();
    }

    private void openSettings() {
        Intent intent = new Intent(this, SettingsActivity.class);
        intent.addFlags(Intent.FLAG_ACTIVITY_NEW_TASK);
        startActivity(intent);
    }

    private boolean hasMicPermission() {
        return checkSelfPermission(Manifest.permission.RECORD_AUDIO) == PackageManager.PERMISSION_GRANTED;
    }

    private void refreshIdleUi(String statusText) {
        if (statusView == null) return;
        String modelTag = prefs.getPrimaryModel().replace("gemini-3.5-", "g3.5-");
        long cd = prefs.getCooldownRemainingSec(prefs.getPrimaryModel());
        if ("Siap rekam".equals(statusText)) {
            String active = cd > 0
                    ? prefs.getFallbackModel().replace("gemini-3.5-", "g3.5-") + " (cd " + (cd / 60 + 1) + "m)"
                    : modelTag;
            statusView.setText("Siap · " + active);
        } else {
            statusView.setText(statusText);
        }
        recordBtn.setText("🎙  Tap untuk Rekam");
        recordBtn.setBackground(makeRounded(COLOR_IDLE, dp(16)));
        recordBtn.setEnabled(true);
        levelBar.setProgress(0);
        cancelBtn.setVisibility(View.GONE);
        retryBtn.setVisibility(recorder.getLastAudioFile().isFile() ? View.VISIBLE : View.GONE);
        if (previewView.getText().length() == 0) {
            String last = prefs.getLastTranscript();
            previewView.setText(last.isEmpty() ? "Tahan 🌐 untuk pilih keyboard lain" : last);
        }
    }

    private void vibrate(long ms) {
        if (!prefs.isHapticEnabled()) return;
        try {
            Vibrator v = (Vibrator) getSystemService(Context.VIBRATOR_SERVICE);
            if (v == null || !v.hasVibrator()) return;
            if (Build.VERSION.SDK_INT >= 26) {
                v.vibrate(VibrationEffect.createOneShot(ms, VibrationEffect.DEFAULT_AMPLITUDE));
            } else {
                v.vibrate(ms);
            }
        } catch (Exception ignored) {
        }
    }

    private Button makeSmallButton(String label, int color) {
        Button b = new Button(this);
        b.setText(label);
        b.setAllCaps(false);
        b.setTextColor(COLOR_TEXT);
        b.setTextSize(TypedValue.COMPLEX_UNIT_SP, 15);
        b.setPadding(0, 0, 0, 0);
        b.setMinimumWidth(0);
        b.setMinWidth(0);
        b.setBackground(makeRounded(color, dp(10)));
        return b;
    }

    private LinearLayout.LayoutParams smallBtnLp() {
        LinearLayout.LayoutParams lp = new LinearLayout.LayoutParams(dp(42), dp(36));
        lp.leftMargin = dp(6);
        return lp;
    }

    private Button makeActionButton(String label, int color) {
        Button b = new Button(this);
        b.setText(label);
        b.setAllCaps(false);
        b.setTextColor(COLOR_TEXT);
        b.setTextSize(TypedValue.COMPLEX_UNIT_SP, 13);
        b.setPadding(dp(8), 0, dp(8), 0);
        b.setBackground(makeRounded(color, dp(12)));
        return b;
    }

    private LinearLayout.LayoutParams flexBtnLp(int left, int right) {
        LinearLayout.LayoutParams lp = new LinearLayout.LayoutParams(0, dp(40), 1f);
        lp.leftMargin = left;
        lp.rightMargin = right;
        return lp;
    }

    private GradientDrawable makeRounded(int color, int radiusPx) {
        GradientDrawable d = new GradientDrawable();
        d.setColor(color);
        d.setCornerRadius(radiusPx);
        return d;
    }

    private int dp(int v) {
        return Math.round(TypedValue.applyDimension(
                TypedValue.COMPLEX_UNIT_DIP, v, getResources().getDisplayMetrics()));
    }
}
