import os
import time
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB, BernoulliNB
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score

def get_corpus():
    # 12 spam and 12 ham messages (total 24 messages)
    documents = [
        # Spam
        "URGENT! You have won a free cash prize! Call now to claim.",
        "Get a low rate personal loan today with no credit check! Click here to apply.",
        "Congratulations! Your mobile number won a luxury prize. Click the link to claim.",
        "Win a free iphone today! Text your email to our security link.",
        "URGENT alert: credit card application approved. Apply now for low interest.",
        "Cash prizes weekly! Claim your bonus voucher now at this url link.",
        "Free entry to our cash draw! Claim now by clicking this link.",
        "Dear customer, your account needs urgent attention. Update details here.",
        "Exclusive offer: low rate insurance loans available today. Click now.",
        "Get free bonus credit today! Call our helpline to activate.",
        "You are selected for a cash reward. Claim your prize immediately.",
        "Urgent loan offer for mobile users. Apply online with no fees.",
        
        # Ham
        "Hey, are we still meeting for lunch today? Let me know when you are free.",
        "Please review the attached project proposal and send me your feedback.",
        "Let's coordinate our meeting schedule for the afternoon reviews.",
        "Are you free for a call later? Need to discuss the project schedule.",
        "Can you send me the feedback on the proposal by tomorrow?",
        "I will be late for lunch today. Meet you at the office later.",
        "Thanks for the project feedback. The client liked the proposal.",
        "Do you want to grab lunch together or meet later in the meeting room?",
        "Could you please review the document and send your thoughts?",
        "Hey, I'm free now. Give me a call when you are back at the office.",
        "Let me know if you need help with the project proposal today.",
        "The manager requested our feedback on the proposal before the meeting."
    ]
    
    labels = ["spam"] * 12 + ["ham"] * 12
    return documents, labels

def main():
    print("=" * 70)
    print("Project 80: Spam Detection with Naive Bayes")
    print("=" * 70)

    # 1. Load Corpus
    print("[*] Loading SMS/Email spam corpus...")
    docs, labels = get_corpus()
    print(f"[+] Loaded {len(docs)} messages across {len(set(labels))} categories.\n")

    # 2. Train-Test Split (stratified)
    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        docs, labels, test_size=0.25, random_state=42, stratify=labels
    )
    print(f"[*] Dataset Split: {len(X_train_raw)} training docs, {len(X_test_raw)} testing docs.")

    # 3. TF-IDF Vectorization
    print("[*] Performing TF-IDF Vectorization...")
    vectorizer = TfidfVectorizer(stop_words='english')
    X_train = vectorizer.fit_transform(X_train_raw).toarray()
    X_test = vectorizer.transform(X_test_raw).toarray()
    feature_names = np.array(vectorizer.get_feature_names_out())
    print(f"[+] Extracted TF-IDF matrix shape: {X_train.shape} (Vocabulary size: {len(feature_names)})\n")

    # 4. Compare Naive Bayes Classifiers
    print("[*] Comparing Naive Bayes Models...")
    models = {
        "Multinomial NB": MultinomialNB(alpha=1.0),
        "Bernoulli NB": BernoulliNB(alpha=1.0)
    }
    model_accuracies = {}
    
    for name, clf in models.items():
        clf.fit(X_train, y_train)
        preds = clf.predict(X_test)
        acc = accuracy_score(y_test, preds)
        model_accuracies[name] = acc
        print(f"  Model: {name:15s} | Test Accuracy: {acc*100:.2f}%")
    print()

    # 5. Train Final Multinomial NB (Best for fractional word occurrences/TF-IDF)
    print("[*] Training final Multinomial Naive Bayes Classifier...")
    start_time = time.time()
    best_clf = MultinomialNB(alpha=1.0)
    best_clf.fit(X_train, y_train)
    training_time = (time.time() - start_time) * 1000
    print(f"[+] Model trained in {training_time:.2f} ms.")

    # 6. Evaluate Final Model
    y_pred = best_clf.predict(X_test)
    test_accuracy = accuracy_score(y_test, y_pred)
    print(f"[+] Final Test Accuracy: {test_accuracy*100:.2f}%\n")
    
    print("[*] Classification Report:")
    report = classification_report(y_test, y_pred, output_dict=True)
    print(classification_report(y_test, y_pred))
    
    # Compute Confusion Matrix
    class_names = sorted(list(set(labels)))  # ['ham', 'spam']
    conf_matrix = confusion_matrix(y_test, y_pred, labels=class_names)

    # 7. Unseen Out-of-Domain Generalization Test
    test_queries = [
        "URGENT! Your mobile number has been selected for a free cash prize! Claim now at our link.",
        "Hey, are we still meeting for lunch today? Let me know when you are free.",
        "Get a low rate personal loan today with no credit check! Click here to apply.",
        "Please review the attached project proposal and send me your feedback."
    ]
    
    print("[*] Predicting categories for unseen out-of-domain queries:")
    X_queries = vectorizer.transform(test_queries).toarray()
    query_predictions = best_clf.predict(X_queries)
    query_probs = best_clf.predict_proba(X_queries)
    
    query_reports = []
    for idx, (query, pred_cat, probs) in enumerate(zip(test_queries, query_predictions, query_probs)):
        conf = probs[class_names.index(pred_cat)]
        query_reports.append({
            "text": query,
            "prediction": pred_cat,
            "confidence": conf
        })
        print(f"  Query: \"{query}\"\n    -> Predicted: {pred_cat:5s} (Confidence: {conf*100:.2f}%)")
    print()

    # 8. Extract Top Indicator Words per Class from Log Probabilities
    print("[*] Extracting top indicator words per class...")
    top_terms_dict = {}
    for c_idx, cat in enumerate(class_names):
        # Log probabilities of features for class c_idx
        log_probs = best_clf.feature_log_prob_[c_idx]
        top_indices = np.argsort(log_probs)[::-1][:5]
        top_terms_dict[cat] = {
            "words": feature_names[top_indices],
            "probs": np.exp(log_probs[top_indices])
        }
        print(f"  Class '{cat}': {', '.join(feature_names[top_indices])}")
    print()

    # 9. Render 2x2 Visual Dashboard
    print("[*] Generating dashboard...")
    plt.style.use('dark_background')
    fig, axes = plt.subplots(2, 2, figsize=(18, 14), facecolor='#0F172A')
    fig.suptitle("Project 80: Spam Detection with Naive Bayes", fontsize=24, fontweight='bold', color='#E2E8F0', y=0.96)

    # Subplot 1 (Top Left): Model Accuracy Comparison
    ax1 = axes[0, 0]
    ax1.set_facecolor('#1E293B')
    model_names = list(model_accuracies.keys())
    acc_values = [acc * 100 for acc in model_accuracies.values()]
    
    bars1 = ax1.bar(model_names, acc_values, color=['#38BDF8', '#10B981'], width=0.4, edgecolor='#0F172A', linewidth=1.5)
    ax1.set_ylabel("Test Set Accuracy (%)", color='#94A3B8', fontsize=11)
    ax1.tick_params(colors='#94A3B8')
    ax1.grid(True, axis='y', linestyle=':', color='#334155', alpha=0.5)
    ax1.set_ylim(0, 110)
    
    for bar in bars1:
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2., height + 2, f"{height:.1f}%", ha='center', va='bottom', color='#F8FAFC', fontweight='bold')
        
    ax1.set_title("Naive Bayes Model Comparison", color='#38BDF8', fontsize=15, pad=15, fontweight='bold')

    # Subplot 2 (Top Right): Confusion Matrix Heatmap
    ax2 = axes[0, 1]
    ax2.set_facecolor('#1E293B')
    im2 = ax2.imshow(conf_matrix, cmap="Blues", aspect='auto')
    cbar2 = fig.colorbar(im2, ax=ax2, pad=0.03, shrink=0.85)
    cbar2.ax.tick_params(colors='#94A3B8')
    
    ticks = np.arange(len(class_names))
    ax2.set_xticks(ticks)
    ax2.set_xticklabels(class_names, color='#94A3B8', fontsize=10)
    ax2.set_yticks(ticks)
    ax2.set_yticklabels(class_names, color='#94A3B8', fontsize=10)
    
    for i in range(len(class_names)):
        for j in range(len(class_names)):
            score = conf_matrix[i, j]
            text_color = "black" if score > (np.max(conf_matrix) / 2) else "white"
            ax2.text(j, i, f"{score}", ha="center", va="center", color=text_color, fontweight='bold', fontsize=14)
            
    ax2.set_xlabel("Predicted Class", color='#94A3B8', fontsize=11, labelpad=8)
    ax2.set_ylabel("True Class", color='#94A3B8', fontsize=11, labelpad=8)
    ax2.tick_params(colors='#94A3B8')
    ax2.set_title("Multinomial NB Confusion Matrix", color='#10B981', fontsize=15, pad=15, fontweight='bold')

    # Subplot 3 (Bottom Left): Top Ham & Spam Indicator Words (horizontal bar plots)
    ax3 = axes[1, 0]
    ax3.set_facecolor('#1E293B')
    ax3.axis('off')
    card3 = plt.Rectangle((0.02, 0.02), 0.96, 0.96, transform=ax3.transAxes, facecolor='#1E293B', edgecolor='#334155', linewidth=1.5)
    ax3.add_patch(card3)
    
    # Nested horizontal bar plots
    pos_ham = [0.08, 0.15, 0.38, 0.65]
    pos_spam = [0.54, 0.15, 0.38, 0.65]
    
    # Draw Ham
    ax_ham = ax3.inset_axes(pos_ham)
    ax_ham.set_facecolor('#0F172A')
    words_ham = top_terms_dict["ham"]["words"]
    probs_ham = top_terms_dict["ham"]["probs"]
    y_pos_ham = np.arange(len(words_ham))
    ax_ham.barh(y_pos_ham, probs_ham, color='#10B981', height=0.5, edgecolor='#0F172A')
    ax_ham.set_yticks(y_pos_ham)
    ax_ham.set_yticklabels(words_ham, color='#F8FAFC', fontsize=10, fontweight='bold')
    ax_ham.set_xlabel("Feature Probability P(word|Ham)", color='#94A3B8', fontsize=8)
    ax_ham.tick_params(colors='#94A3B8', labelsize=8)
    ax_ham.invert_yaxis()
    ax_ham.set_title("HAM (Normal)", color='#10B981', fontsize=12, fontweight='bold')
    
    # Draw Spam
    ax_spam = ax3.inset_axes(pos_spam)
    ax_spam.set_facecolor('#0F172A')
    words_spam = top_terms_dict["spam"]["words"]
    probs_spam = top_terms_dict["spam"]["probs"]
    y_pos_spam = np.arange(len(words_spam))
    ax_spam.barh(y_pos_spam, probs_spam, color='#EF4444', height=0.5, edgecolor='#0F172A')
    ax_spam.set_yticks(y_pos_spam)
    ax_spam.set_yticklabels(words_spam, color='#F8FAFC', fontsize=10, fontweight='bold')
    ax_spam.set_xlabel("Feature Probability P(word|Spam)", color='#94A3B8', fontsize=8)
    ax_spam.tick_params(colors='#94A3B8', labelsize=8)
    ax_spam.invert_yaxis()
    ax_spam.set_title("SPAM (Junk)", color='#EF4444', fontsize=12, fontweight='bold')

    ax3.set_title("Top 5 Feature Likelihoods P(word|Class)", color='#F59E0B', fontsize=15, pad=15, fontweight='bold')

    # Subplot 4 (Bottom Right): Generalization evaluation report
    ax4 = axes[1, 1]
    ax4.set_facecolor('#1E293B')
    ax4.axis('off')
    card4 = plt.Rectangle((0.02, 0.02), 0.96, 0.96, transform=ax4.transAxes, facecolor='#1E293B', edgecolor='#334155', linewidth=1.5)
    ax4.add_patch(card4)
    
    ax4.text(0.06, 0.88, "OUT-OF-DOMAIN SPAM FILTER GENERALIZATION TEST", color='#EC4899', fontsize=12, fontweight='bold')
    
    y_offset = 0.72
    for idx, rep in enumerate(query_reports):
        q_wrapped = rep["text"]
        if len(q_wrapped) > 65:
            q_wrapped = q_wrapped[:62] + "..."
            
        color_pred = '#EF4444' if rep['prediction'] == 'spam' else '#10B981'
        ax4.text(0.08, y_offset, f"Message:  \"{q_wrapped}\"", color='#E2E8F0', fontsize=10, fontfamily='monospace')
        ax4.text(0.08, y_offset - 0.05, f"➔ Flagged: {rep['prediction'].upper():5s}   |   Confidence score: {rep['confidence']*100:.2f}%", 
                 color=color_pred, fontsize=10.5, fontweight='bold')
        
        if idx < len(query_reports) - 1:
            ax4.plot([0.08, 0.92], [y_offset - 0.08, y_offset - 0.08], color='#334155', linestyle='-', linewidth=1.0)
            
        y_offset -= 0.19

    ax4.set_title("Filter Inference & Generalization Report", color='#EC4899', fontsize=15, pad=15, fontweight='bold')

    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    save_path = "spam_detection_results.png"
    plt.savefig(save_path, dpi=120, bbox_inches='tight', facecolor='#0F172A')
    plt.close()
    
    print(f"\n[+] Spam detection dashboard saved to '{save_path}'")
    print("=" * 70)

if __name__ == "__main__":
    main()
