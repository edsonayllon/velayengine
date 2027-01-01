// Generated into Android exports that sell things through Google Play (`velay.json`
// `export.play_billing`). Talks to Play's billing library on the main thread, and tells the Rust
// player what happened (`player/play.rs`) as the JSON of its store results, through one native
// method the player registers before it calls `start`.
package dev.velay;

import android.app.Activity;
import android.app.Application;
import android.os.Bundle;
import android.os.Handler;
import android.os.Looper;
import android.util.Log;
import com.android.billingclient.api.AcknowledgePurchaseParams;
import com.android.billingclient.api.BillingClient;
import com.android.billingclient.api.BillingClient.BillingResponseCode;
import com.android.billingclient.api.BillingClientStateListener;
import com.android.billingclient.api.BillingFlowParams;
import com.android.billingclient.api.BillingResult;
import com.android.billingclient.api.ConsumeParams;
import com.android.billingclient.api.PendingPurchasesParams;
import com.android.billingclient.api.ProductDetails;
import com.android.billingclient.api.Purchase;
import com.android.billingclient.api.PurchasesUpdatedListener;
import com.android.billingclient.api.QueryProductDetailsParams;
import com.android.billingclient.api.QueryPurchasesParams;
import java.util.ArrayList;
import java.util.Collections;
import java.util.HashMap;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;
import org.json.JSONArray;
import org.json.JSONException;
import org.json.JSONObject;

public final class VelayBilling implements PurchasesUpdatedListener, Application.ActivityLifecycleCallbacks {
    private static final String TAG = "velay_billing";
    private static final long RETRY_MS = 15000;
    private static VelayBilling self;

    /** The Rust player's callback: one store result, as JSON. */
    static native void result(String json);

    private final Activity activity;
    private final BillingClient client;
    private final Handler main = new Handler(Looper.getMainLooper());
    private final Map<String, ProductDetails> products = new HashMap<>();
    /** The game's list, and those of it that are bought once and kept. */
    private List<String> ids = new ArrayList<>();
    private Set<String> kept = new HashSet<>();
    /** Purchases the game was told of this run, and those it is done with. */
    private final Set<String> told = new HashSet<>();
    private final Set<String> finished = new HashSet<>();
    private final List<Runnable> waiting = new ArrayList<>();
    private boolean connecting;
    private String buying = "";

    private VelayBilling(Activity activity) {
        this.activity = activity;
        client = BillingClient.newBuilder(activity)
                .setListener(this)
                .enablePendingPurchases(PendingPurchasesParams.newBuilder().enableOneTimeProducts().build())
                .enableAutoServiceReconnection()
                .build();
        activity.getApplication().registerActivityLifecycleCallbacks(this);
    }

    public static void start(Activity activity) {
        activity.runOnUiThread(() -> {
            if (self == null || self.activity != activity) {
                self = new VelayBilling(activity);
            }
            self.connect();
        });
    }

    /** What the game sells (ids, a line each), and which of them are kept rather than used up. */
    public static void products(String ids, String kept) {
        run(() -> {
            self.ids = lines(ids);
            self.kept = new HashSet<>(lines(kept));
            self.connected(() -> {
                self.ask();
                self.purchases(false);
            });
        });
    }

    public static void buy(String id) {
        run(() -> self.launch(id));
    }

    /** The game's server granted this purchase: it's used up, and can be bought again. */
    public static void finish(String token) {
        run(() -> {
            self.finished.add(token);
            self.connected(() -> self.consume(token));
        });
    }

    public static void restore() {
        run(() -> self.connected(() -> self.purchases(true)));
    }

    private static void run(Runnable r) {
        new Handler(Looper.getMainLooper()).post(() -> {
            if (self != null) {
                r.run();
            }
        });
    }

    private static List<String> lines(String s) {
        List<String> out = new ArrayList<>();
        for (String l : s.split("\n")) {
            if (!l.isEmpty()) {
                out.add(l);
            }
        }
        return out;
    }

    /** Runs `r` once Play answers (now, if it does already). */
    private void connected(Runnable r) {
        if (client.isReady()) {
            r.run();
        } else {
            waiting.add(r);
            connect();
        }
    }

    private void connect() {
        if (connecting || client.isReady()) {
            return;
        }
        connecting = true;
        client.startConnection(new BillingClientStateListener() {
            @Override
            public void onBillingSetupFinished(BillingResult r) {
                main.post(() -> {
                    connecting = false;
                    if (r.getResponseCode() == BillingResponseCode.OK) {
                        List<Runnable> now = new ArrayList<>(waiting);
                        waiting.clear();
                        for (Runnable w : now) {
                            w.run();
                        }
                    } else {
                        Log.w(TAG, "Google Play isn't ready: " + r);
                        if (!buying.isEmpty()) {
                            over("failed", r);
                        }
                        // A phone without Google Play is asked again only when there is a reason to.
                        if (r.getResponseCode() != BillingResponseCode.BILLING_UNAVAILABLE) {
                            main.postDelayed(VelayBilling.this::connect, RETRY_MS);
                        }
                    }
                });
            }

            @Override
            public void onBillingServiceDisconnected() {
                main.post(() -> connecting = false);
            }
        });
    }

    /** Titles and prices, as Play shows them here. */
    private void ask() {
        if (ids.isEmpty()) {
            return;
        }
        List<QueryProductDetailsParams.Product> list = new ArrayList<>();
        for (String id : ids) {
            list.add(QueryProductDetailsParams.Product.newBuilder().setProductId(id).setProductType(BillingClient.ProductType.INAPP).build());
        }
        client.queryProductDetailsAsync(QueryProductDetailsParams.newBuilder().setProductList(list).build(), (r, found) -> main.post(() -> {
            if (r.getResponseCode() != BillingResponseCode.OK) {
                Log.w(TAG, "no products: " + r);
                return;
            }
            JSONArray out = new JSONArray();
            for (ProductDetails d : found.getProductDetailsList()) {
                ProductDetails.OneTimePurchaseOfferDetails offer = d.getOneTimePurchaseOfferDetails();
                if (offer == null) {
                    continue;
                }
                products.put(d.getProductId(), d);
                out.put(json("id", d.getProductId(), "title", d.getName(), "price", offer.getFormattedPrice()));
            }
            send(json("type", "products", "products", out));
        }));
    }

    private void launch(String id) {
        ProductDetails d = products.get(id);
        buying = id;
        if (d == null) {
            over("failed", null);
            connected(this::ask);
            return;
        }
        BillingFlowParams params = BillingFlowParams.newBuilder()
                .setProductDetailsParamsList(Collections.singletonList(
                        BillingFlowParams.ProductDetailsParams.newBuilder().setProductDetails(d).build()))
                .build();
        BillingResult r = client.launchBillingFlow(activity, params);
        if (r.getResponseCode() != BillingResponseCode.OK) {
            answered(r);
        }
    }

    @Override
    public void onPurchasesUpdated(BillingResult r, List<Purchase> list) {
        main.post(() -> {
            if (r.getResponseCode() == BillingResponseCode.OK && list != null) {
                buying = "";
                for (Purchase p : list) {
                    take(p);
                }
            } else {
                answered(r);
            }
        });
    }

    /** The purchase under way didn't go through. */
    private void answered(BillingResult r) {
        if (r.getResponseCode() == BillingResponseCode.ITEM_ALREADY_OWNED) {
            // Paid for before and never finished: the game gets it again.
            told.clear();
            purchases(false);
        }
        over(r.getResponseCode() == BillingResponseCode.USER_CANCELED ? "cancelled" : "failed", r);
    }

    private void over(String result, BillingResult r) {
        String why = r == null ? "Google Play has no such product" : r.getDebugMessage();
        send(json("type", "purchase", "product", buying, "result", result, "reason", why, "store", "google_play"));
        buying = "";
    }

    /** Everything paid for and not used up: what was bought before, or finished elsewhere. */
    private void purchases(boolean restored) {
        QueryPurchasesParams ask = QueryPurchasesParams.newBuilder().setProductType(BillingClient.ProductType.INAPP).build();
        client.queryPurchasesAsync(ask, (r, list) -> main.post(() -> {
            if (r.getResponseCode() != BillingResponseCode.OK) {
                if (restored) {
                    send(json("type", "owned", "owned", new JSONArray(), "restored", true, "cached", true, "problem", "failed"));
                }
                return;
            }
            JSONArray owned = new JSONArray();
            for (Purchase p : list) {
                if (p.getPurchaseState() != Purchase.PurchaseState.PURCHASED) {
                    continue;
                }
                boolean keep = false;
                for (String id : p.getProducts()) {
                    if (kept.contains(id)) {
                        owned.put(id);
                        keep = true;
                    }
                }
                if (keep) {
                    acknowledge(p);
                } else {
                    take(p);
                }
            }
            send(json("type", "owned", "owned", owned, "restored", restored));
        }));
    }

    private void take(Purchase p) {
        String token = p.getPurchaseToken();
        if (finished.contains(token)) {
            // The last try to use it up didn't reach Play.
            consume(token);
            return;
        }
        for (String id : p.getProducts()) {
            if (p.getPurchaseState() == Purchase.PurchaseState.PENDING) {
                // Paid in cash, or waiting for a parent: it arrives when it's paid.
                send(json("type", "purchase", "product", id, "result", "pending", "store", "google_play"));
            } else if (p.getPurchaseState() == Purchase.PurchaseState.PURCHASED && told.add(token)) {
                send(json("type", "purchase", "product", id, "result", "purchased", "transaction", token, "receipt", p.getOriginalJson(), "store", "google_play"));
                if (kept.contains(id)) {
                    acknowledge(p);
                }
            }
        }
    }

    /** Play gives the money back for a purchase nobody acknowledges within three days. */
    private void acknowledge(Purchase p) {
        if (!p.isAcknowledged()) {
            client.acknowledgePurchase(AcknowledgePurchaseParams.newBuilder().setPurchaseToken(p.getPurchaseToken()).build(), r -> {
                if (r.getResponseCode() != BillingResponseCode.OK) {
                    Log.w(TAG, "not acknowledged: " + r);
                }
            });
        }
    }

    private void consume(String token) {
        client.consumeAsync(ConsumeParams.newBuilder().setPurchaseToken(token).build(), (r, t) -> {
            if (r.getResponseCode() != BillingResponseCode.OK) {
                Log.w(TAG, "not used up, will be tried again: " + r);
            }
        });
    }

    private static JSONObject json(Object... pairs) {
        JSONObject out = new JSONObject();
        try {
            for (int i = 0; i < pairs.length; i += 2) {
                out.put((String) pairs[i], pairs[i + 1]);
            }
        } catch (JSONException e) {
            Log.w(TAG, e);
        }
        return out;
    }

    private static void send(JSONObject o) {
        result(o.toString());
    }

    /** Back from elsewhere: a purchase may have been paid meanwhile. */
    @Override
    public void onActivityResumed(Activity a) {
        if (a == activity) {
            if (client.isReady()) {
                purchases(false);
            } else {
                connect();
            }
        }
    }

    @Override
    public void onActivityDestroyed(Activity a) {
        if (a == activity) {
            activity.getApplication().unregisterActivityLifecycleCallbacks(this);
            client.endConnection();
            if (self == this) {
                self = null;
            }
        }
    }

    @Override
    public void onActivityCreated(Activity a, Bundle state) {}

    @Override
    public void onActivityStarted(Activity a) {}

    @Override
    public void onActivityPaused(Activity a) {}

    @Override
    public void onActivityStopped(Activity a) {}

    @Override
    public void onActivitySaveInstanceState(Activity a, Bundle state) {}
}
