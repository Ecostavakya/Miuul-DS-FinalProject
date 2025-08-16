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


role_metrics = {
    'IGL': ['kast', 'kd', 'score'],
    'Entry': ['first_kill_count', 'adr', 'kd'],
    'Lurker': ['kd', 'headshot_percentage', 'damage_health'],
    'AWPer': ['kd', 'first_kill_count', '1v2_won'],
    'Rifler': ['headshot_percentage', 'adr', 'kd'],
    'Support': ['assist_count', 'kast', 'bomb_defused_count'],
    'Star Rifler': ['kd', 'score', 'adr']
}


plt.figure(figsize=(14, 7))
sns.barplot(
    data=best_players.sort_values(by='score_total', ascending=False),
    x='name',
    y='score_total',
    hue='selected_role',
    dodge=False
)
plt.title("🔝 Her Roldeki En İyi 3 Oyuncu (Toplam Skor Bazlı)", fontsize=14)
plt.xlabel("Oyuncular")
plt.ylabel("Toplam Normalize Skor")
plt.xticks(rotation=45)
plt.legend(title="Rol")
plt.tight_layout()
plt.show()

plt.figure(figsize=(10, 6))
sns.barplot(
    data=recommended_team.sort_values(by='score_total', ascending=False),
    x='selected_role',
    y='score_total',
    hue='name',
    dodge=False
)
plt.title("🎯 Önerilen Takım (Rol Bazlı En Yüksek Skorlu Oyuncular)", fontsize=14)
plt.xlabel("Rol")
plt.ylabel("Toplam Normalize Skor")
plt.legend(title="Oyuncu")
plt.tight_layout()
plt.show()


role_colors = {
    'IGL': '#e6194b',
    'Entry': '#3cb44b',
    'Lurker': '#ffe119',
    'AWPer': '#4363d8',
    'Rifler': '#f58231',
    'Support': '#911eb4',
    'Star Rifler': '#46f0f0'
}

for role in best_players['selected_role'].unique():
    role_df = best_players[best_players['selected_role'] == role].copy()
    color = role_colors.get(role, 'gray')

    plt.figure(figsize=(8, 5))
    sns.barplot(
        data=role_df.sort_values(by='score_total', ascending=False),
        x='name',
        y='score_total',
        color=color
    )
    plt.title(f'🔝 En İyi 3 Oyuncu - {role}', fontsize=14)
    plt.xlabel("Oyuncular")
    plt.ylabel("Toplam Normalize Skor")
    plt.ylim(0, 1)  # normalize olduğu için 0-1 aralığında tut
    plt.tight_layout()
    plt.show()


recommended_team_sorted = recommended_team.sort_values(by='score_total', ascending=False)

role_colors = {
    'IGL': '#e6194b',
    'Entry': '#3cb44b',
    'Lurker': '#ffe119',
    'AWPer': '#4363d8',
    'Rifler': '#f58231',
    'Support': '#911eb4',
    'Star Rifler': '#46f0f0'
}

bar_colors = recommended_team_sorted['selected_role'].map(role_colors)

plt.figure(figsize=(10, 6))
sns.barplot(
    data=recommended_team_sorted,
    x='name',
    y='score_total',
    hue='selected_role',
    palette=role_colors
)

plt.title("🎯 Önerilen En İyi 5'li Takım", fontsize=16)
plt.xlabel("Oyuncular", fontsize=12)
plt.ylabel("Toplam Normalize Skor", fontsize=12)
plt.ylim(0, 1)
plt.xticks(rotation=30)
plt.legend(title='Rol', loc='upper right')  # veya legend=False ile gizleyebilirsin
plt.tight_layout()
plt.show()