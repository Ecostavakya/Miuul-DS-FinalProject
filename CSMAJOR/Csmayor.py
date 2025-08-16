import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('TkAgg')


df_weapons = pd.read_csv('datasets/weapons_data.csv')
df_players = pd.read_csv('datasets/Player_Kills.csv')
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


df_roles = pd.DataFrame(list(player_roles.items()), columns=['name', 'role'])


df_merged = pd.merge(df_players, df_roles, on='name', how='left')


missing_roles = df_merged[df_merged['role'].isna()]
if not missing_roles.empty:
    print("Rolü tanımlanmayan oyuncular:\n", missing_roles['name'].unique())


role_summary = df_merged.groupby('role')['kill_count'].agg(['sum', 'mean', 'count']).reset_index()
role_summary = role_summary.sort_values(by='sum', ascending=False)
print(role_summary)


plt.figure(figsize=(10, 8))
sns.boxplot(data=df_merged, x='role', y='kill_count')
plt.title('Kill Count Distribution by Player Role')
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()


plt.figure(figsize=(8, 5))
sns.barplot(data=role_summary, x='role', y='sum', palette='viridis')
plt.title('Total Kills by Role')
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()



def assign_segment(df):
    df = df.sort_values(by='kill_count', ascending=False).reset_index(drop=True)
    n = len(df)

    thresholds = {
        'Krallar': int(0.1 * n),
        'İyiler': int(0.5 * n),
        'Orta Sınıf': int(0.8 * n),
        'Halk': n
    }

    segments = []
    for i in range(n):
        if i < thresholds['Krallar']:
            segments.append('Krallar')
        elif i < thresholds['İyiler']:
            segments.append('İyiler')
        elif i < thresholds['Orta Sınıf']:
            segments.append('Orta Sınıf')
        else:
            segments.append('Halk')
    df['segment'] = segments
    return df



segmented = df_merged.groupby('role', group_keys=False).apply(assign_segment, include_groups=False)



segmented = segmented.merge(df_merged[['name', 'role']], on='name', how='left')


print(segmented[['name', 'role', 'kill_count', 'segment']])



segment_summary = segmented.groupby('segment')['kill_count'].mean().reset_index()

plt.figure(figsize=(8,5))
sns.barplot(
    data=segment_summary,
    x='segment',
    y='kill_count',
    order=['Krallar', 'İyiler', 'Orta Sınıf', 'Halk'],
    palette='viridis'
)
plt.title('Segmentlere Göre Ortalama Kill Sayısı')
plt.ylabel('Ortalama Kill')
plt.xlabel('Segment')
plt.tight_layout()
plt.show()



role_segment_counts = segmented.groupby(['role', 'segment']).size().unstack(fill_value=0)

segment_order = ['Krallar', 'İyiler', 'Orta Sınıf', 'Halk']
role_segment_counts = role_segment_counts.reindex(columns=segment_order)

ax = role_segment_counts.plot(
    kind='bar',
    stacked=True,
    figsize=(12,7),
    colormap='tab20'
)

plt.title('Rollere Göre Segment Dağılımı')
plt.ylabel('Oyuncu Sayısı')
plt.xlabel('Rol')


for i, role in enumerate(role_segment_counts.index):
    cum_height = 0
    for segment in segment_order:
        count = role_segment_counts.loc[role, segment]
        if count > 0:

            players = segmented[(segmented['role'] == role) & (segmented['segment'] == segment)]['name'].tolist()
            players_text = ', '.join(players[:2])

            ax.text(
                i, cum_height + count / 2,
                players_text,
                ha='center', va='center', fontsize=8, rotation=90
            )
        cum_height += count

plt.legend(title='Segment', bbox_to_anchor=(1.05, 1), loc='upper left')
plt.tight_layout()
plt.show()

segment_order = ['Krallar', 'İyiler', 'Orta Sınıf', 'Halk']

# Rollere ve segmentlere göre oyuncu sayısı tablosu
role_segment_counts = (
    segmented
    .groupby(['role', 'segment'])
    .size()
    .unstack(fill_value=0)
    .reindex(columns=segment_order)
)

plt.figure(figsize=(10, 6))
sns.heatmap(
    role_segment_counts,
    annot=True,       # Hücre içine sayı yazısı
    fmt='d',          # Integer format
    cmap='YlGnBu',    # Renk skalası
    cbar_kws={'label': 'Oyuncu Sayısı'}
)

plt.title('Rollere Göre Segment Dağılımı Isı Haritası')
plt.xlabel('Segment')
plt.ylabel('Rol')
plt.tight_layout()
plt.show()

plt.figure(figsize=(12, 8))

sns.scatterplot(
    data=segmented,
    x='role',
    y='kill_count',
    hue='segment',
    size='kill_count',
    sizes=(40, 250),
    alpha=0.7,
    palette='Set2',
    edgecolor='k',
    legend='full'
)

plt.title('Oyuncuların Kill Sayısı ve Segmentleri Rollere Göre')
plt.xlabel('Rol')
plt.ylabel('Kill Sayısı')
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()


plt.figure(figsize=(14, 9))


ax = sns.scatterplot(
    data=segmented,
    x='role',
    y='kill_count',
    hue='segment',
    size='kill_count',
    sizes=(50, 250),
    alpha=0.7,
    palette='Set2',
    edgecolor='black',
    legend='full'
)

for i in range(len(segmented)):
    row = segmented.iloc[i]
    ax.text(
        row['role'],
        row['kill_count'] + 1,  # Yazıyı biraz yukarı kaydır
        row['name'],
        fontsize=8,
        ha='center',
        va='bottom'
    )

plt.title('Rollere Göre Oyuncuların Kill Sayısı ve Segmentleri (İsimli Scatter Plot)', fontsize=14)
plt.xlabel('Rol')
plt.ylabel('Kill Sayısı')
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()