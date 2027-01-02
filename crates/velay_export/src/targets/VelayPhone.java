// Generated into Android phone exports: the activity the game runs in. It fills the whole screen,
// says what of it a camera covers, and opens the keyboard. The system's NativeActivity has no text
// field for a keyboard to type in, and its window is the game's alone to draw in, so the field
// stands in a bar of its own over the keyboard; what is typed goes to the game as it is typed
// (`player/keyboard.rs`).
package dev.velay;

import android.app.Activity;
import android.app.Dialog;
import android.content.Context;
import android.graphics.Color;
import android.graphics.drawable.ColorDrawable;
import android.os.Build;
import android.os.Bundle;
import android.os.Process;
import android.text.Editable;
import android.text.InputFilter;
import android.text.InputType;
import android.text.TextWatcher;
import android.view.Gravity;
import android.view.KeyEvent;
import android.view.View;
import android.view.ViewGroup;
import android.view.Window;
import android.view.WindowInsets;
import android.view.WindowManager;
import android.view.inputmethod.EditorInfo;
import android.view.inputmethod.InputMethodManager;
import android.widget.EditText;

public class VelayPhone extends VelayActivity {
    private static volatile String margins = "0 0 0 0";
    private static Bar bar;

    /** What the player did in the field: `typed`, `submit` or `leave`, and its whole text. */
    static native void edited(long field, String step, String value);

    /** What the screen's cutout covers, in pixels: top, right, bottom, left. */
    static String margins() {
        return margins;
    }

    @Override
    protected void onCreate(Bundle state) {
        Window w = getWindow();
        WindowManager.LayoutParams p = w.getAttributes();
        p.layoutInDisplayCutoutMode = Build.VERSION.SDK_INT >= 30
                ? WindowManager.LayoutParams.LAYOUT_IN_DISPLAY_CUTOUT_MODE_ALWAYS
                : WindowManager.LayoutParams.LAYOUT_IN_DISPLAY_CUTOUT_MODE_SHORT_EDGES;
        w.setAttributes(p);
        super.onCreate(state);
        w.getDecorView().setOnApplyWindowInsetsListener((v, in) -> {
            margins = covered(in);
            return v.onApplyWindowInsets(in);
        });
        fill();
    }

    private static String covered(WindowInsets in) {
        android.view.DisplayCutout c = in.getDisplayCutout();
        if (c == null) {
            return "0 0 0 0";
        }
        return c.getSafeInsetTop() + " " + c.getSafeInsetRight() + " " + c.getSafeInsetBottom() + " " + c.getSafeInsetLeft();
    }

    /** The system's bars step aside until the player swipes them in. */
    @SuppressWarnings("deprecation")
    private void fill() {
        getWindow().getDecorView().setSystemUiVisibility(View.SYSTEM_UI_FLAG_IMMERSIVE_STICKY
                | View.SYSTEM_UI_FLAG_FULLSCREEN | View.SYSTEM_UI_FLAG_HIDE_NAVIGATION
                | View.SYSTEM_UI_FLAG_LAYOUT_STABLE | View.SYSTEM_UI_FLAG_LAYOUT_FULLSCREEN
                | View.SYSTEM_UI_FLAG_LAYOUT_HIDE_NAVIGATION);
    }

    @Override
    public void onWindowFocusChanged(boolean has) {
        super.onWindowFocusChanged(has);
        if (has) {
            fill();
        }
    }

    /** A game's process is its activity's: another activity started in it would find the last
     * one's game still there, and a second one can't be made. The save was written as it paused. */
    @Override
    protected void onDestroy() {
        Process.killProcess(Process.myPid());
        super.onDestroy();
    }

    /** Opens the keyboard for a field of the game's, in place of any other. */
    static void open(Activity a, String field, String value, String hint, String max, String caps, String enter) {
        a.runOnUiThread(() -> {
            if (bar != null) {
                bar.away();
            }
            if (!a.isFinishing()) {
                bar = new Bar(a, Long.parseLong(field), value, hint, Integer.parseInt(max), caps, enter);
                bar.show();
            }
        });
    }

    /** Shows what the game keeps in the field, where that isn't what was typed. */
    static void show(Activity a, String value) {
        a.runOnUiThread(() -> {
            if (bar != null) {
                bar.set(value);
            }
        });
    }

    static void close(Activity a) {
        a.runOnUiThread(() -> {
            if (bar != null) {
                bar.away();
                bar = null;
            }
        });
    }

    /** One line of text over the keyboard. */
    private static final class Bar extends Dialog {
        private final long field;
        private final EditText text;
        /** The text is being set by the game, or the field is done with: nothing to tell. */
        private boolean quiet;

        Bar(Activity a, long field, String value, String hint, int max, String caps, String enter) {
            super(a, android.R.style.Theme_DeviceDefault_Light_Dialog_NoActionBar);
            this.field = field;
            text = new Line(a);
            text.setSingleLine(true);
            text.setHint(hint);
            int type = InputType.TYPE_CLASS_TEXT | InputType.TYPE_TEXT_FLAG_NO_SUGGESTIONS;
            switch (caps) {
                case "characters": type |= InputType.TYPE_TEXT_FLAG_CAP_CHARACTERS; break;
                case "words": type |= InputType.TYPE_TEXT_FLAG_CAP_WORDS; break;
                case "sentences": type |= InputType.TYPE_TEXT_FLAG_CAP_SENTENCES; break;
                default: break;
            }
            text.setInputType(type);
            java.util.ArrayList<InputFilter> rules = new java.util.ArrayList<>();
            if (max > 0) {
                rules.add(new InputFilter.LengthFilter(max));
            }
            if (caps.equals("characters")) {
                rules.add(new InputFilter.AllCaps());
            }
            text.setFilters(rules.toArray(new InputFilter[0]));
            text.setImeOptions(EditorInfo.IME_FLAG_NO_EXTRACT_UI | EditorInfo.IME_FLAG_NO_FULLSCREEN
                    | (enter.equals("go") ? EditorInfo.IME_ACTION_GO : EditorInfo.IME_ACTION_DONE));
            int pad = Math.round(16 * a.getResources().getDisplayMetrics().density);
            text.setPadding(pad, pad, pad, pad);
            text.setBackgroundColor(Color.WHITE);
            text.setTextColor(Color.BLACK);
            text.setHintTextColor(Color.GRAY);
            text.setText(value);
            text.setSelection(text.length());
            text.addTextChangedListener(new TextWatcher() {
                @Override
                public void beforeTextChanged(CharSequence s, int start, int count, int after) {}

                @Override
                public void onTextChanged(CharSequence s, int start, int before, int count) {}

                @Override
                public void afterTextChanged(Editable s) {
                    tell("typed");
                }
            });
            text.setOnEditorActionListener((v, action, key) -> {
                if (key == null || key.getAction() == KeyEvent.ACTION_DOWN) {
                    finish("submit");
                }
                return true;
            });
            setContentView(text, new ViewGroup.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT));
            setCanceledOnTouchOutside(true);
            setOnCancelListener(d -> finish("leave"));
            Window w = getWindow();
            w.setBackgroundDrawable(new ColorDrawable(Color.TRANSPARENT));
            w.setGravity(Gravity.BOTTOM);
            w.setLayout(WindowManager.LayoutParams.MATCH_PARENT, WindowManager.LayoutParams.WRAP_CONTENT);
            w.clearFlags(WindowManager.LayoutParams.FLAG_DIM_BEHIND);
            w.setSoftInputMode(WindowManager.LayoutParams.SOFT_INPUT_STATE_ALWAYS_VISIBLE
                    | WindowManager.LayoutParams.SOFT_INPUT_ADJUST_RESIZE);
        }

        @Override
        public void onWindowFocusChanged(boolean has) {
            super.onWindowFocusChanged(has);
            if (has) {
                text.requestFocus();
                InputMethodManager keys = (InputMethodManager) getContext().getSystemService(Context.INPUT_METHOD_SERVICE);
                text.post(() -> keys.showSoftInput(text, 0));
            }
        }

        void set(String value) {
            int caret = text.getSelectionEnd();
            quiet = true;
            text.setText(value);
            text.setSelection(Math.min(Math.max(caret, 0), text.length()));
            quiet = false;
        }

        /** Away without a word: the game has let go of the field. */
        void away() {
            quiet = true;
            dismiss();
        }

        private void finish(String step) {
            tell(step);
            quiet = true;
            if (bar == this) {
                bar = null;
            }
            dismiss();
        }

        private void tell(String step) {
            if (!quiet) {
                edited(field, step, text.getText().toString());
            }
        }

        /** The field, which puts the whole bar away when Back would only hide the keyboard. */
        private final class Line extends EditText {
            Line(Context c) {
                super(c);
            }

            @Override
            public boolean onKeyPreIme(int code, KeyEvent e) {
                if (code == KeyEvent.KEYCODE_BACK) {
                    if (e.getAction() == KeyEvent.ACTION_UP) {
                        finish("leave");
                    }
                    return true;
                }
                return super.onKeyPreIme(code, e);
            }
        }
    }
}
