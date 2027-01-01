// Generated into Android exports that turn on Google sign-in (`velay.json` `export.sign_in`
// includes "google"). Asks Android's Credential Manager (in the framework since Android 14; an
// older phone asks Play services, through VelaySignIn) for a Google ID token, and hands the result
// to the Rust player through one native method, which it registers when it first signs in.
package dev.velay;

import android.app.Activity;
import android.content.Intent;
import android.credentials.Credential;
import android.credentials.CredentialManager;
import android.credentials.CredentialOption;
import android.credentials.GetCredentialException;
import android.credentials.GetCredentialRequest;
import android.credentials.GetCredentialResponse;
import android.os.Build;
import android.os.Bundle;
import android.os.CancellationSignal;
import android.os.OutcomeReceiver;

public final class VelayAuth implements OutcomeReceiver<GetCredentialResponse, GetCredentialException> {
    /** The Google ID option's type and bundle keys (as Google's identity library writes them). */
    private static final String PREFIX = "com.google.android.libraries.identity.googleid.";
    private static final String TYPE = PREFIX + "TYPE_GOOGLE_ID_TOKEN_CREDENTIAL";

    /** The Rust player's callback: ok, the ID token, or why not. */
    static native void result(boolean ok, String token, String error);

    /** Shows Android's account sheet; `serverClientId` is the game server's OAuth web client id. */
    public static void signIn(Activity activity, String serverClientId) {
        if (Build.VERSION.SDK_INT < 34) {
            // By name: a build for Android 14 and later leaves it out, with its libraries.
            activity.startActivity(new Intent().setClassName(activity, "dev.velay.VelaySignIn").putExtra("client", serverClientId));
            return;
        }
        try {
            Bundle ask = new Bundle();
            ask.putString(PREFIX + "BUNDLE_KEY_SERVER_CLIENT_ID", serverClientId);
            ask.putBoolean(PREFIX + "BUNDLE_KEY_FILTER_BY_AUTHORIZED_ACCOUNTS", false);
            ask.putBoolean(PREFIX + "BUNDLE_KEY_AUTO_SELECT_ENABLED", true);
            CredentialOption option = new CredentialOption.Builder(TYPE, ask, ask).build();
            GetCredentialRequest request = new GetCredentialRequest.Builder(new Bundle()).addCredentialOption(option).build();
            CredentialManager manager = activity.getSystemService(CredentialManager.class);
            if (manager == null) {
                result(false, null, "this device has no Credential Manager");
                return;
            }
            manager.getCredential(activity, request, new CancellationSignal(), activity.getMainExecutor(), new VelayAuth());
        } catch (Throwable t) {
            result(false, null, String.valueOf(t));
        }
    }

    @Override
    public void onResult(GetCredentialResponse response) {
        Credential c = response.getCredential();
        String token = TYPE.equals(c.getType()) ? c.getData().getString(PREFIX + "BUNDLE_KEY_ID_TOKEN") : null;
        if (token == null) {
            result(false, null, "Google gave no ID token (" + c.getType() + ")");
        } else {
            result(true, token, null);
        }
    }

    @Override
    public void onError(GetCredentialException e) {
        boolean cancelled = GetCredentialException.TYPE_USER_CANCELED.equals(e.getType());
        result(false, null, cancelled ? "cancelled" : e.getType() + ": " + e.getMessage());
    }
}
