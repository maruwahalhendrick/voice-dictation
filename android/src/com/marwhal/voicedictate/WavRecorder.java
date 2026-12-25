package com.marwhal.voicedictate;

import android.media.AudioFormat;
import android.media.AudioRecord;
import android.media.MediaRecorder;

import java.io.BufferedOutputStream;
import java.io.File;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.RandomAccessFile;
import java.util.concurrent.atomic.AtomicBoolean;

/**
 * Lightweight 16 kHz mono 16-bit PCM WAV recorder using Android AudioRecord.
 * Produces standard RIFF/WAVE files accepted natively by Gemini REST API with live RMS meter.
 */
public final class WavRecorder {
    public static final int SAMPLE_RATE = 16000;
    public static final double MIN_DURATION_SEC = 0.4;
    public static final long MAX_DURATION_MS = 300_000L; // 5 minutes

    public interface LevelListener {
        void onProgress(float normalizedRms, long elapsedMs);
        void onMaxDurationReached();
    }

    public static final class StopResult {
        public final File wavFile;
        public final double durationSec;

        public StopResult(File wavFile, double durationSec) {
            this.wavFile = wavFile;
            this.durationSec = durationSec;
        }
    }

    private final File cacheDir;
    private final AtomicBoolean recording = new AtomicBoolean(false);
    private Thread workerThread;
    private volatile File activeFile;
    private volatile long startedAtMs;
    private volatile long pcmBytesWritten;
    private volatile String recordError;

    public WavRecorder(File cacheDir) {
        this.cacheDir = cacheDir;
    }

    public boolean isRecording() {
        return recording.get();
    }

    public File getLastAudioFile() {
        return new File(cacheDir, "vd-last.wav");
    }

    public synchronized void start(final LevelListener listener) throws IOException {
        if (recording.get()) return;
        int minBuf = AudioRecord.getMinBufferSize(
                SAMPLE_RATE, AudioFormat.CHANNEL_IN_MONO, AudioFormat.ENCODING_PCM_16BIT);
        if (minBuf <= 0) {
            throw new IOException("AudioRecord tidak didukung di perangkat ini.");
        }
        final int bufSize = Math.max(minBuf * 2, SAMPLE_RATE / 2); // >= 250ms buffer
        final AudioRecord ar = new AudioRecord(
                MediaRecorder.AudioSource.VOICE_RECOGNITION,
                SAMPLE_RATE,
                AudioFormat.CHANNEL_IN_MONO,
                AudioFormat.ENCODING_PCM_16BIT,
                bufSize);
        if (ar.getState() != AudioRecord.STATE_INITIALIZED) {
            ar.release();
            throw new IOException("Gagal menginisialisasi mikrofon (pastikan izin RECORD_AUDIO aktif).");
        }

        if (!cacheDir.exists()) {
            cacheDir.mkdirs();
        }
        final File tmpFile = new File(cacheDir, "vd-recording.wav");
        activeFile = tmpFile;
        pcmBytesWritten = 0L;
        recordError = null;
        startedAtMs = System.currentTimeMillis();
        recording.set(true);

        workerThread = new Thread(new Runnable() {
            @Override
            public void run() {
                byte[] buffer = new byte[Math.min(bufSize, 3200)]; // ~100ms chunks
                BufferedOutputStream bos = null;
                boolean hitMax = false;
                try {
                    bos = new BufferedOutputStream(new FileOutputStream(tmpFile), 16384);
                    bos.write(new byte[44]); // placeholder WAV header
                    ar.startRecording();
                    while (recording.get()) {
                        int read = ar.read(buffer, 0, buffer.length);
                        if (read > 0) {
                            bos.write(buffer, 0, read);
                            pcmBytesWritten += read;
                            long elapsed = System.currentTimeMillis() - startedAtMs;
                            if (listener != null) {
                                listener.onProgress(computeNormalizedRms(buffer, read), elapsed);
                            }
                            if (elapsed >= MAX_DURATION_MS) {
                                recording.set(false);
                                hitMax = true;
                                break;
                            }
                        } else if (read < 0) {
                            recordError = "Error membaca mikrofon (code " + read + ")";
                            recording.set(false);
                            break;
                        }
                    }
                    bos.flush();
                    bos.close();
                    bos = null;
                    if (pcmBytesWritten > 0) {
                        writeWavHeader(tmpFile, pcmBytesWritten, SAMPLE_RATE, 1, 16);
                    }
                } catch (Exception e) {
                    recordError = e.getMessage();
                    recording.set(false);
                } finally {
                    if (bos != null) {
                        try { bos.close(); } catch (IOException ignored) {}
                    }
                    try { ar.stop(); } catch (Exception ignored) {}
                    ar.release();
                    if (hitMax && listener != null) {
                        listener.onMaxDurationReached();
                    }
                }
            }
        }, "vd-wav-rec");
        workerThread.start();
    }

    public synchronized StopResult stop() throws IOException {
        recording.set(false);
        Thread t = workerThread;
        workerThread = null;
        if (t != null) {
            try {
                t.join(2500);
            } catch (InterruptedException ignored) {
                Thread.currentThread().interrupt();
            }
        }
        File tmp = activeFile;
        activeFile = null;
        if (recordError != null) {
            if (tmp != null) tmp.delete();
            throw new IOException(recordError);
        }
        double durSec = pcmBytesWritten / (double) (SAMPLE_RATE * 2);
        if (tmp == null || !tmp.isFile() || durSec < MIN_DURATION_SEC) {
            if (tmp != null) tmp.delete();
            throw new IOException("Rekaman terlalu singkat (< 0.4 detik).");
        }
        File last = getLastAudioFile();
        if (last.exists()) last.delete();
        if (!tmp.renameTo(last)) {
            return new StopResult(tmp, durSec);
        }
        return new StopResult(last, durSec);
    }

    public synchronized void cancel() {
        recording.set(false);
        Thread t = workerThread;
        workerThread = null;
        if (t != null) {
            try { t.join(1500); } catch (InterruptedException ignored) {}
        }
        if (activeFile != null) {
            activeFile.delete();
            activeFile = null;
        }
    }

    private static float computeNormalizedRms(byte[] pcm, int len) {
        int samples = len / 2;
        if (samples == 0) return 0f;
        double sumSq = 0.0;
        for (int i = 0; i + 1 < len; i += 2) {
            short s = (short) ((pcm[i] & 0xFF) | (pcm[i + 1] << 8));
            sumSq += s * (double) s;
        }
        double rms = Math.sqrt(sumSq / samples) / 32768.0;
        // Boost typical speech level (~0.02..0.25) into 0..1 visual meter
        return (float) Math.min(1.0, Math.sqrt(rms * 6.0));
    }

    private static void writeWavHeader(File file, long pcmLen, int sampleRate, int channels, int bits) throws IOException {
        long byteRate = (long) sampleRate * channels * bits / 8;
        int blockAlign = channels * bits / 8;
        long riffSize = 36 + pcmLen;
        byte[] h = new byte[44];
        h[0] = 'R'; h[1] = 'I'; h[2] = 'F'; h[3] = 'F';
        putIntLE(h, 4, (int) riffSize);
        h[8] = 'W'; h[9] = 'A'; h[10] = 'V'; h[11] = 'E';
        h[12] = 'f'; h[13] = 'm'; h[14] = 't'; h[15] = ' ';
        putIntLE(h, 16, 16); // PCM chunk size
        putShortLE(h, 20, 1); // PCM format
        putShortLE(h, 22, channels);
        putIntLE(h, 24, sampleRate);
        putIntLE(h, 28, (int) byteRate);
        putShortLE(h, 32, blockAlign);
        putShortLE(h, 34, bits);
        h[36] = 'd'; h[37] = 'a'; h[38] = 't'; h[39] = 'a';
        putIntLE(h, 40, (int) pcmLen);

        RandomAccessFile raf = new RandomAccessFile(file, "rw");
        try {
            raf.seek(0);
            raf.write(h);
        } finally {
            raf.close();
        }
    }

    private static void putIntLE(byte[] b, int off, int v) {
        b[off] = (byte) (v & 0xFF);
        b[off + 1] = (byte) ((v >> 8) & 0xFF);
        b[off + 2] = (byte) ((v >> 16) & 0xFF);
        b[off + 3] = (byte) ((v >> 24) & 0xFF);
    }

    private static void putShortLE(byte[] b, int off, int v) {
        b[off] = (byte) (v & 0xFF);
        b[off + 1] = (byte) ((v >> 8) & 0xFF);
    }
}
