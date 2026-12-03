# Dictionnaire des variables

Placez un fichier `data/portfolio.csv` (une ligne par contrat et période d'exposition) avec les colonnes ci-dessous ; sinon `main.py` génère un portefeuille synthétique de 30 000 lignes (graine 42).

| Colonne | Type | Rôle | Description |
|---|---|---|---|
| `exposure` | réel | exposition (offset) | Durée d'exposition en années, $`0 < e \le 1`$ |
| `claim_count` | entier | cible fréquence | Nombre de sinistres sur la période d'exposition ($`\ge 0`$) |
| `claim_amount_total` | réel | cible sévérité | Coût total des sinistres de la ligne en euros (0 si aucun sinistre) |
| `vehicle_age` | réel | variable explicative | Âge du véhicule en années |
| `driver_age` | réel | variable explicative | Âge du conducteur en années (découpé en tranches fixes 18-24, 25-29, 30-49, 50-69, 70+) |
| `vehicle_power` | entier | variable explicative | Puissance fiscale du véhicule (4 à 12) |
| `region` | catégorie | variable explicative | Centre (référence), IDF, Nord, Ouest, Sud |
| `vehicle_use` | catégorie | variable explicative | Prive (référence), Professionnel |
| `bonus_malus` | réel | variable explicative | Coefficient bonus-malus × 100 (50 = bonus maximal) |

## Contrôles bloquants (`validate_schema`)

- colonnes obligatoires présentes, aucune valeur manquante ;
- exposition strictement positive et au plus égale à un an ;
- `claim_count` entier positif ou nul ;
- montant négatif interdit ; montant non nul sans sinistre interdit ; sinistre sans montant strictement positif interdit ;
- modalités de `region` et `vehicle_use` dans les listes ci-dessus.

Les tranches d'âge et les modalités de référence sont **fixées a priori** (aucune information apprise sur les données), ce qui évite toute fuite entre apprentissage et test.
