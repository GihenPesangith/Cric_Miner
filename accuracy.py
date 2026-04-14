import pandas as pd
from mlxtend.frequent_patterns import apriori, association_rules

# Example dataset (basket format: each row = transaction/player stats encoded as 0/1)
data = {
    'Runs_50+': [1, 0, 1, 0, 1],
    'SR_100+':  [1, 1, 0, 1, 1],
    'Boundary_Hitter': [0, 1, 1, 0, 1]
}
df = pd.DataFrame(data)

# Mine frequent itemsets
freq_items = apriori(df, min_support=0.2, use_colnames=True)
rules = association_rules(freq_items, metric="confidence", min_threshold=0.5)

# ✅ Function to calculate accuracy
def rule_accuracy(rules, df):
    accs = []
    for _, row in rules.iterrows():
        antecedents = list(row['antecedents'])
        consequents = list(row['consequents'])

        # Rows where antecedents hold
        mask_A = df[antecedents].all(axis=1)
        total_A = mask_A.sum()

        if total_A == 0:
            acc = 0
        else:
            mask_AB = df[antecedents + consequents].all(axis=1)
            acc = mask_AB.sum() / total_A

        accs.append(acc)

    rules['accuracy'] = accs
    return rules

# Apply
rules = rule_accuracy(rules, df)

print(rules[['antecedents','consequents','support','confidence','lift','accuracy']])
