import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('TkAgg')


df_weapons = pd.read_csv('datasets/weapons_data.csv')
print(df_weapons.head())

plot_order = (df_weapons
              .sort_values(by='Kills', ascending=False)
              ['Weapon Name']
              .iloc[:20]
              .values)

sns.barplot(
    data=df_weapons,
    x='Kills',
    y='Weapon Name',
    order=plot_order
).set_title('Top 20 Weapons by Kills at Copenhagen Major')
plt.tight_layout()
plt.show()


df_players = pd.read_csv('datasets/Player_Kills.csv')
print(df_players.head())

plot_order = (df_players
              .sort_values(by='kill_count', ascending=False)
              ['name']
              .iloc[:20]
              .values)

sns.barplot(
    data=df_players,
    x='kill_count',
    y='name',
    order=plot_order,
    hue='team_name',
    dodge=False
).set_title('Top 20 Players by Kills at Copenhagen Major')
plt.legend([], [], frameon=False)
plt.tight_layout()
plt.show()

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