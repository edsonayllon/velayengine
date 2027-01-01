// Generated into Android exports that turn on Google sign-in for phones older than Android 14,
// whose Credential Manager isn't in the system: an activity of its own, since only an activity
// hears back from Google's account sheet. Nothing of it is seen but the sheet.
package dev.velay;

import android.app.Activity;
import android.app.PendingIntent;
import android.content.Intent;
import android.content.IntentSender;
import android.os.Bundle;
import com.google.android.gms.auth.api.identity.GetSignInIntentRequest;
import com.google.android.gms.auth.api.identity.Identity;
import com.google.android.gms.common.api.ApiException;
import com.google.android.gms.common.api.CommonStatusCodes;

public final class VelaySignIn extends Activity {
    /** The intent's extra with the game server's OAuth web client id. */
    static final String CLIENT = "client";
    private static final int SHEET = 1;
    private boolean answered;

    @Override
    protected void onCreate(Bundle state) {
        super.onCreate(state);
        if (state != null) {
            // Made again over a sheet that is already up, whose answer still comes here.
            return;
        }
        GetSignInIntentRequest ask = GetSignInIntentRequest.builder().setServerClientId(getIntent().getStringExtra(CLIENT)).build();
        Identity.getSignInClient(this).getSignInIntent(ask).addOnSuccessListener(this, this::show).addOnFailureListener(this, this::failed);
    }

    private void show(PendingIntent sheet) {
        try {
            startIntentSenderForResult(sheet.getIntentSender(), SHEET, null, 0, 0, 0);
        } catch (IntentSender.SendIntentException e) {
            failed(e);
        }
    }

    @Override
    protected void onActivityResult(int request, int result, Intent data) {
        super.onActivityResult(request, result, data);
        if (request != SHEET) {
            return;
        }
        if (result == RESULT_CANCELED && data == null) {
            answer(null, "cancelled");
            return;
        }
        try {
            String token = Identity.getSignInClient(this).getSignInCredentialFromIntent(data).getGoogleIdToken();
            answer(token, token == null ? "Google gave no ID token" : null);
        } catch (ApiException e) {
            failed(e);
        }
    }

    private void failed(Exception e) {
        boolean cancelled = e instanceof ApiException && ((ApiException) e).getStatusCode() == CommonStatusCodes.CANCELED;
        answer(null, cancelled ? "cancelled" : String.valueOf(e));
    }

    private void answer(String token, String error) {
        answered = true;
        VelayAuth.result(token != null, token, error);
        finish();
    }

    @Override
    protected void onDestroy() {
        if (isFinishing() && !answered) {
            // Closed before the sheet came up.
            VelayAuth.result(false, null, "cancelled");
        }
        super.onDestroy();
    }
}
