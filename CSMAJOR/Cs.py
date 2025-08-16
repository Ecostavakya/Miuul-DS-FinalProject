import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import matplotlib
matplotlib.use('TkAgg')



df_players = pd.read_csv("datasets/Player_Kills.csv")


player_roles = {
    'jL': 'Entry',
    'b1t': 'Rifler',
    'w0nderful': 'AWPer',
    'frozen': 'Rifler',
    'broky': 'AWPer',
    'iM': 'Entry',
    'ropz': 'Lurker',
    'm0NESY': 'AWPer',
    'rain': 'Entry',
    'karrigan': 'IGL',
    'Aleksib': 'IGL',
    'NiKo': 'Star Rifler',
    'nexa': 'Support',
    'huNter': 'Rifler',
    'flameZ': 'Entry',
    'HooXi': 'IGL',
    'Spinx': 'Rifler',
    'ZywOo': 'AWPer',
    'mezii': 'Support',
    'donk': 'Entry',
}

df_roles = pd.DataFrame(player_roles.items(), columns=['name', 'role'])
df_merged = df_players.merge(df_roles, on='name')


def assign_segment(df):
    df = df.sort_values(by='kill_count', ascending=False).copy().reset_index(drop=True)
    n = len(df)
    top_n = max(int(0.1 * n), 1)
    mid_n = max(int(0.4 * n), 1)

    df.loc[:top_n - 1, 'segment'] = 'Krallar'
    df.loc[top_n:top_n + mid_n - 1, 'segment'] = 'Asiller'
    df.loc[top_n + mid_n:, 'segment'] = 'Halk'

    return df



segmented = (
    df_merged
    .groupby('role', group_keys=False)
    .apply(lambda x: assign_segment(x.copy()))
    .reset_index(drop=True)
)


role_segment_avg = (
    segmented
    .groupby(['role', 'segment'], as_index=False)['kill_count']
    .mean()
    .rename(columns={'kill_count': 'predicted_kill_count'})
)


segmented_pred = segmented.merge(role_segment_avg, on=['role', 'segment'])


plt.figure(figsize=(14, 8))
segmented_pred_sorted = segmented_pred.sort_values(by='kill_count', ascending=False)

sns.barplot(
    data=segmented_pred_sorted,
    x='name',
    y='kill_count',
    hue='segment',
    dodge=False,
    alpha=0.6
)

sns.barplot(
    data=segmented_pred_sorted,
    x='name',
    y='predicted_kill_count',
    hue='segment',
    dodge=False,
    edgecolor='black',
    facecolor='none'
)

plt.title('Gerçek ve Tahmini Kill Sayıları (Rol ve Segment Bazlı)', fontsize=16)
plt.xlabel('Oyuncular', fontsize=12)
plt.ylabel('Kill Sayısı', fontsize=12)
plt.xticks(rotation=45)
plt.legend(title='Segment', loc='upper right')
plt.tight_layout()
plt.show()
