from itertools import combinations
import pandas as pd
import numpy as np
import prince
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import chi2_contingency
import warnings
warnings.filterwarnings('ignore')

# Configuration des graphiques
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

class ACMAnalysis:
    """Classe pour effectuer une ACM complète"""
    
    def __init__(self, data, variables_qualitatives, variable_quantitative=None):
        """
        Initialisation de l'analyse ACM
        
        Parameters:
        -----------
        data : DataFrame
            Données brutes
        variables_qualitatives : list
            Liste des noms des variables qualitatives
        variable_quantitative : str, optional
            Nom de la variable quantitative à discrétiser
        """
        self.data = data.copy()

        # Vérifier et gérer les valeurs manquantes
        print("\n Vérification des valeurs manquantes...")
        missing = self.data[variables_qualitatives].isna().sum()
        
        if missing.sum() > 0:
            print("\n Valeurs manquantes détectées:")
            for var in missing[missing > 0].index:
                pct = (missing[var] / len(data)) * 100
                print(f"   - {var}: {missing[var]} ({pct:.2f}%)")
            
            # Supprimer les lignes avec valeurs manquantes
            self.data = self.data.dropna(subset=variables_qualitatives)
            print(f"\n {len(data) - len(self.data)} lignes supprimées")
        else:
            print("Aucune valeur manquante détectée")
        
        # Reset index après nettoyage
        self.data = self.data.reset_index(drop=True)
        self.variables_qualitatives = variables_qualitatives
        self.variable_quantitative = variable_quantitative
        self.n = len(self.data)  # nombre d'individus
        self.p = len(variables_qualitatives)  # nombre de variables
        
        print(f"Données chargées : {self.n} individus, {self.p} variables qualitatives")
        
    def discretiser_variable_quantitative(self, n_classes=3, labels=None):
        """
        Transforme la variable quantitative en qualitative avec intervalles basés sur les labels
        
        Parameters:
        -----------
        n_classes : int
            Nombre de classes (doit correspondre au nombre de labels)
        labels : list
            Noms des classes qui définissent les intervalles
            Format: ['0-5', '5-10', '10+'] 
            Le format 'X-Y' définit l'intervalle [X, Y[
            Le format 'X+' définit l'intervalle [X, max]
        
        
        """
        if self.variable_quantitative is None:
            print(" Aucune variable quantitative spécifiée")
            return
        
        var_name = self.variable_quantitative
        
        # Labels par défaut si non fournis
        if labels is None:
            labels = [f"Classe_{i+1}" for i in range(n_classes)]
            # Discrétisation automatique par quantiles (comportement original)
            self.data[f"{var_name}_cat"] = pd.qcut(
                self.data[var_name], 
                q=n_classes, 
                labels=labels,
                duplicates='drop'
            )
        else:
            # Extraction des intervalles à partir des labels
            intervalles = []
            
            for label in labels:
                if '-' in label:
                    # Format 'X-Y'
                    parts = label.split('-')
                    borne_inf = float(parts[0])
                    if borne_inf not in intervalles:
                        intervalles.append(borne_inf)
                    if len(parts) > 1 and parts[1] and parts[1] != '':
                        borne_sup = float(parts[1])
                        if borne_sup not in intervalles:
                            intervalles.append(borne_sup)
                elif '+' in label:
                    # Format 'X+'
                    borne = float(label.replace('+', ''))
                    if borne not in intervalles:
                        intervalles.append(borne)
            
            # Ajouter la borne supérieure si nécessaire (max de la variable)
            if len(intervalles) == len(labels):
                intervalles.append(self.data[var_name].max() + 0.1)
            
            # Trier les intervalles
            intervalles = sorted(intervalles)
            
            print(f"\n{'='*60}")
            print(f"DISCRÉTISATION DE '{var_name}'")
            print(f"{'='*60}")
            print(f"Intervalles extraits: {intervalles}")
            print(f"Labels: {labels}")
            
            # Discrétisation avec intervalles personnalisés
            self.data[f"{var_name}_cat"] = pd.cut(
                self.data[var_name],
                bins=intervalles,
                labels=labels,
                include_lowest=True,
                right=False
            )
        
        # Ajouter à la liste des variables qualitatives
        if f"{var_name}_cat" not in self.variables_qualitatives:
            self.variables_qualitatives.append(f"{var_name}_cat")
            self.p = len(self.variables_qualitatives)
        
        print(f"\nVariable '{var_name}' discrétisée en {n_classes} classes")
        print(f"\nDistribution:")
        print(self.data[f'{var_name}_cat'].value_counts().sort_index())
        print()
    
    def statistiques_descriptives(self):
        """Affiche les statistiques descriptives des variables"""
        print("=" * 80)
        print(" STATISTIQUES DESCRIPTIVES")
        print("=" * 80)
        
        for var in self.variables_qualitatives:
            print(f"\n Variable: {var}")
            counts = self.data[var].value_counts()
            print(f"   Nombre de modalités: {len(counts)}")
            print(f"   Distribution:")
            for modalite, effectif in counts.items():
                pourcentage = (effectif / self.n) * 100
                print(f"     - {modalite}: {effectif} ({pourcentage:.2f}%)")
        
        print("\n" + "=" * 80)
    
    def calculer_J_total_modalites(self):
        """Calcule J, le nombre total de modalités"""
        J = sum([self.data[var].nunique() for var in self.variables_qualitatives])
        return J
    
    def tester_independance(self):
        """
        Teste l'indépendance entre toutes les paires de variables avec le test du Chi²
        """
        print("\n" + "=" * 80)
        print(" TESTS D'INDÉPENDANCE (CHI²)")
        print("=" * 80)
        
        resultats_tests = []
        
        for var1, var2 in combinations(self.variables_qualitatives, 2):
            contingency_table = pd.crosstab(self.data[var1], self.data[var2])
            chi2, p_value, dof, expected = chi2_contingency(contingency_table)
            
            # Déterminer la significativité
            if p_value < 0.001:
                signif = "***"
                interpretation = "Très significatif"
            elif p_value < 0.01:
                signif = "**"
                interpretation = "Significatif"
            elif p_value < 0.05:
                signif = "*"
                interpretation = "Significatif"
            else:
                signif = "ns"
                interpretation = "Non significatif"
            
            resultats_tests.append({
                'Variable 1': var1,
                'Variable 2': var2,
                'χ²': chi2,
                'p-value': p_value,
                'ddl': dof,
                'Signif.': signif,
                'Interprétation': interpretation
            })
            
            print(f"\n{var1} × {var2}:")
            print(f"   χ² = {chi2:.2f}, p-value = {p_value:.4f}, ddl = {dof} {signif}")
            print(f"   -> {interpretation}")
        
        # Créer un DataFrame des résultats
        self.tests_chi2 = pd.DataFrame(resultats_tests)
        
        print("\n" + "=" * 80)
        print("RÉSUMÉ DES TESTS")
        print("=" * 80)
        print(self.tests_chi2.to_string(index=False))
        print("\nLégende: *** p<0.001, ** p<0.01, * p<0.05, ns = non significatif")
        
        return self.tests_chi2

    def effectuer_acm(self, n_components=5):
        """
        Effectue l'ACM avec la bibliothèque prince
        
        Parameters:
        -----------
        n_components : int
            Nombre de composantes à calculer
        """
        print("\n" + "=" * 80)
        print(" ANALYSE DES CORRESPONDANCES MULTIPLES (ACM)")
        print("=" * 80)
        
        # Sélectionner uniquement les variables qualitatives
        data_acm = self.data[self.variables_qualitatives]
        
        # Créer et ajuster le modèle ACM
        self.mca = prince.MCA(
            n_components=n_components,
            n_iter=3,
            copy=True,
            check_input=True,
            engine='sklearn',
            random_state=42
        )
        
        self.mca = self.mca.fit(data_acm)
        
        # Coordonnées des individus et modalités
        self.coord_individus = self.mca.row_coordinates(data_acm)
        self.coord_modalites = self.mca.column_coordinates(data_acm)
        
        print(" ACM effectuée avec succès")
        print(f"   Nombre d'axes calculés: {n_components}")
        
    def calculer_inertie_totale(self):
        """
        Calcule l'inertie totale selon la formule du cours
        Inertie totale = J/p - 1
        """
        J = self.calculer_J_total_modalites()
        inertie_totale = (J / self.p) - 1
        
        print(f"\n INERTIE TOTALE")
        print(f"   J (nombre total de modalités) = {J}")
        print(f"   p (nombre de variables) = {self.p}")
        print(f"   Inertie totale = J/p - 1 = {J}/{self.p} - 1 = {inertie_totale:.4f}")
        
        return inertie_totale
    
    def correction_benzecri(self, eigenvalues):
        """
        Correction de Benzécri (1970)
        λ̃ = [(p/(p-1)) * (λ - 1/p)]²
        """
        p = self.p
        seuil = 1 / p
        
        # Valeurs propres corrigées
        lambda_corrigees = []
        for lam in eigenvalues:
            if lam > seuil:
                lambda_corr = ((p / (p - 1)) * (lam - (1 / p))) ** 2
                lambda_corrigees.append(lambda_corr)
            else:
                lambda_corrigees.append(0)
        
        # Inertie totale corrigée (Benzécri)
        S_B = sum(lambda_corrigees)
        
        return lambda_corrigees, S_B
    
    def correction_greenacre(self, eigenvalues):
        """
        Correction de Greenacre (1993)
        S_G = (p/(p-1)) * [Σλ² - (J-p)/p²]
        """
        p = self.p
        J = self.calculer_J_total_modalites()
        
        # Somme des λ²
        somme_lambda2 = sum([lam ** 2 for lam in eigenvalues])
        
        # Inertie totale corrigée (Greenacre)
        S_G = (p / (p - 1)) * (somme_lambda2 - ((J - p) / (p ** 2)))
        
        # Valeurs propres corrigées (même formule que Benzécri)
        lambda_corrigees, _ = self.correction_benzecri(eigenvalues)
        
        return lambda_corrigees, S_G
    
    def analyser_valeurs_propres(self):
        """
        Analyse des valeurs propres avec corrections de Benzécri et Greenacre
        """
        print("\n" + "=" * 80)
        print("ANALYSE DES VALEURS PROPRES")
        print("=" * 80)
        
        eigenvalues = self.mca.eigenvalues_[:self.mca.n_components]
        
        # Utiliser la somme RÉELLE de toutes les valeurs propres
        inertie_totale_reelle = self.mca.eigenvalues_.sum()
        
        # Inertie totale théorique
        inertie_totale_theorique = self.calculer_inertie_totale()
        
        print(f"\nComparaison des inerties:")
        print(f"   - Inertie théorique (J/p-1): {inertie_totale_theorique:.4f}")
        print(f"   - Inertie réelle (Σλ): {inertie_totale_reelle:.4f}")
        
        # Seuil de sélection (valeur propre moyenne)
        seuil = 1 / self.p
        print(f"\n Seuil de sélection (1/p) = 1/{self.p} = {seuil:.4f}")
        print(f"   ->  Retenir les valeurs propres > {seuil:.4f}\n")
        
        # Corrections
        lambda_benzecri, S_B = self.correction_benzecri(eigenvalues)
        lambda_greenacre, S_G = self.correction_greenacre(eigenvalues)
        
        # Tableau des résultats
        resultats = pd.DataFrame({
            'λ': eigenvalues,
            '% Inertie': (eigenvalues / inertie_totale_reelle) * 100,
            '% Cumulé': np.cumsum((eigenvalues / inertie_totale_reelle) * 100),
            'λ² (Burt)': eigenvalues ** 2,
            'λ̃ (Benzécri)': lambda_benzecri,
            '% Inertie Benzécri': (np.array(lambda_benzecri) / S_B) * 100 if S_B > 0 else 0,
            '% Cumulé Benzécri': np.cumsum((np.array(lambda_benzecri) / S_B) * 100) if S_B > 0 else 0,
            'λ̃ (Greenacre)': lambda_greenacre,
            '% Inertie Greenacre': (np.array(lambda_greenacre) / S_G) * 100 if S_G > 0 else 0,
            '% Cumulé Greenacre': np.cumsum((np.array(lambda_greenacre) / S_G) * 100) if S_G > 0 else 0,
        })
        
        resultats.index = [f'Axe {i+1}' for i in range(len(eigenvalues))]
        
        print("Tableau des valeurs propres:")
        print(resultats.to_string())
        
        # Affichage style R - Eigenvalues
        print("\n" + "="*80)
        print("Eigenvalues")
        print("="*80)
        dims = [f"Dim.{i+1}" for i in range(len(eigenvalues))]
        
        # Ligne des dimensions
        print(f"{'':20s}", end="")
        for dim in dims:
            print(f"{dim:>10s}", end="")
        print()
        
        # Variance
        print(f"{'Variance':20s}", end="")
        for val in eigenvalues:
            print(f"{val:>10.3f}", end="")
        print()
        
        # % of var
        pcts = (eigenvalues / inertie_totale_reelle) * 100
        print(f"{'% of var.':20s}", end="")
        for pct in pcts:
            print(f"{pct:>10.3f}", end="")
        print()
        
        # Cumulative % of var
        pcts_cum = np.cumsum(pcts)
        print(f"{'Cumulative % of var.':20s}", end="")
        for pct_cum in pcts_cum:
            print(f"{pct_cum:>10.3f}", end="")
        print()
        
        # Nombre d'axes à retenir
        n_axes_retenus = sum(eigenvalues > seuil)
        print(f"\nNombre d'axes retenus (λ > {seuil:.4f}): {n_axes_retenus}")
        
        print(f"\n Inerties totales:")
        print(f"   - Inertie réelle (Σλ): {inertie_totale_reelle:.4f}")
        print(f"   - Somme Benzécri (S_B): {S_B:.4f}")
        print(f"   - Somme Greenacre (S_G): {S_G:.4f}")
        
        self.resultats_vp = resultats
        self.S_B = S_B
        self.S_G = S_G
        self.inertie_totale_reelle = inertie_totale_reelle
        
        return resultats
    
    def calculer_contributions(self):
        """
        Calcule les contributions des modalités et individus aux axes
        """
        print("\n" + "=" * 80)
        print("CONTRIBUTIONS AUX AXES")
        print("=" * 80)
        
        # Contributions des modalités
        self.contrib_modalites = self.mca.column_contributions_
        print("\nContributions des modalités calculées")
        
        # Contributions des individus
        self.contrib_individus = self.mca.row_contributions_
        print("Contributions des individus calculées")
        
        # Affichage style R
        print("\n" + "="*80)
        print("> var$contrib")
        print()
        
        # Préparer le DataFrame pour affichage
        contrib_display = self.contrib_modalites.copy()
        contrib_display.columns = [f"Dim {i+1}" for i in range(contrib_display.shape[1])]
        
        # Afficher avec pandas to_string pour un format propre
        print(contrib_display.to_string())
        print()
        
    def calculer_cos2(self):
        """
        Calcule les qualités de représentation (cos²)
        """
        print("\n" + "=" * 80)
        print("QUALITÉS DE REPRÉSENTATION (cos²)")
        print("=" * 80)
        
        # Cos² des modalités
        self.cos2_modalites = self.mca.column_cosine_similarities(self.data[self.variables_qualitatives])
        print("\n Cos² des modalités calculées")
        
        # Cos² des individus
        self.cos2_individus = self.mca.row_cosine_similarities(self.data[self.variables_qualitatives])
        print(" Cos² des individus calculées")
        
        # Affichage style R
        print("\n" + "="*80)
        print("Multiple Correspondence Analysis Results for variables")
        print("="*80)
        print("> var$cos2")
        print()
        
        # Préparer le DataFrame pour affichage
        cos2_display = self.cos2_modalites.copy()
        cos2_display.columns = [f"Dim {i+1}" for i in range(cos2_display.shape[1])]
        
        # Afficher avec pandas to_string pour un format propre
        print(cos2_display.to_string())
        print()
    
    def calculer_eta2(self):
        """
        Calcule le rapport de corrélation η² pour chaque variable
        η² mesure la liaison entre une variable qualitative et un axe quantitatif
        """
        print("\n" + "=" * 80)
        print("RAPPORTS DE CORRÉLATION (η²)")
        print("=" * 80)
        
        eta2_results = {}
        
        for var in self.variables_qualitatives:
            eta2_var = []
            for dim in range(self.mca.n_components):
                # Coordonnées des individus sur l'axe dim
                coord = self.coord_individus.iloc[:, dim]
                
                # DataFrame temporaire pour alignement
                temp_df = pd.DataFrame({
                    'coord': coord.values,
                    'var': self.data[var].values
                })

                # Variance inter-groupes
                variance_totale = coord.var()
                
                # Moyennes par groupe
                moyennes_groupes = temp_df.groupby('var')['coord'].mean()
                
                # Effectifs par groupe
                effectifs = self.data[var].value_counts()
                
                # Variance inter
                variance_inter = sum(
                    effectifs[mod] * (moyennes_groupes[mod] - coord.mean()) ** 2 
                    for mod in effectifs.index
                ) / len(coord)
                
                # η² = variance inter / variance totale
                eta2 = variance_inter / variance_totale if variance_totale > 0 else 0
                eta2_var.append(eta2)
            
            eta2_results[var] = eta2_var
        
        self.eta2 = pd.DataFrame(
            eta2_results,
            index=[f'Dim {i+1}' for i in range(self.mca.n_components)]
        ).T
        
        print("\n" + "="*80)
        print("Categorical variables (eta2)")
        print("="*80)
        
        # Affichage formaté des 3 premières dimensions
        n_dims_display = min(3, self.eta2.shape[1])
        print(f"{'':20s}", end="")
        for i in range(n_dims_display):
            print(f"Dim.{i+1:d}    ", end="")
        print()
        
        for var in self.eta2.index:
            print(f"{var:20s}| ", end="")
            for i in range(n_dims_display):
                print(f"{self.eta2.iloc[self.eta2.index.get_loc(var), i]:6.3f} ", end="")
            print("|")
        print()
        
        return self.eta2
    
    def interpreter_axes(self, n_axes=2):
        """
        Interprétation des axes factoriels
        """
        print("\n" + "=" * 80)
        print(f" INTERPRÉTATION DES {n_axes} PREMIERS AXES")
        print("=" * 80)
        
        for dim in range(n_axes):
            print(f"\n{'='*50}")
            print(f"AXE {dim + 1}")
            print(f"{'='*50}")
            
            # Modalités contribuant le plus
            contrib_dim = self.contrib_modalites.iloc[:, dim].sort_values(ascending=False)
            
            print(f"\n Top 5 des modalités contribuant le plus:")
            for i, (modalite, contrib) in enumerate(contrib_dim.head(5).items(), 1):
                cos2 = self.cos2_modalites.loc[modalite, dim]
                coord = self.coord_modalites.loc[modalite, dim]
                print(f"   {i}. {modalite}")
                print(f"      Contribution: {contrib:.2f}%")
                print(f"      Cos²: {cos2:.3f}")
                print(f"      Coordonnée: {coord:.3f}")
            
            # Variables liées à l'axe
            print(f"\n Variables liées à l'axe {dim + 1} (η²):")
            eta2_dim = self.eta2.iloc[:, dim].sort_values(ascending=False)
            for var, eta2_val in eta2_dim.items():
                print(f"   - {var}: η² = {eta2_val:.3f}", end="")
                if eta2_val > 0.5:
                    print("  Forte liaison")
                elif eta2_val > 0.3:
                    print("  Liaison modérée")
                else:
                    print("  Faible liaison")
    
    def creer_tous_les_graphiques(self, output_dir='graphiques_acm'):
        """
        Crée tous les graphiques nécessaires pour le rapport
        """
        import os
        os.makedirs(output_dir, exist_ok=True)
        
        print("\n" + "=" * 80)
        print(" GÉNÉRATION DES GRAPHIQUES")
        print("=" * 80)
        
        # 1. Scree plot (éboulis des valeurs propres)
        self._plot_scree(output_dir)
        
        # 2. Plan factoriel des modalités avec cos²
        self._plot_modalites_cos2(output_dir)
        
        # 3. Plan factoriel des modalités avec contributions
        self._plot_modalites_contrib(output_dir)
        
        # 4. Contributions des modalités à Dim1
        self._plot_contrib_modalites_dim1(output_dir)
        
        # 5. Contributions des modalités à Dim2
        self._plot_contrib_modalites_dim2(output_dir)
        
        # 6. Plan factoriel des individus avec cos²
        self._plot_individus_cos2(output_dir)
        
        # 7. Contributions des individus à Dim1
        self._plot_contrib_individus_dim1(output_dir)
        
        # 8. Contributions des individus à Dim2
        self._plot_contrib_individus_dim2(output_dir)
        
        # 9. Biplot (individus + modalités)
        self._plot_biplot(output_dir)
        
        # 10. Graphique des variables (η²)
        self._plot_variables_eta2(output_dir)
        
        print(f"\n Tous les graphiques ont été sauvegardés dans '{output_dir}/'")
    
    def _plot_scree(self, output_dir):
        """Graphique en éboulis (Scree plot)"""
        fig, ax = plt.subplots(figsize=(10, 6))
        
        eigenvalues = self.mca.eigenvalues_[:self.mca.n_components]
        dimensions = [f"{i+1}" for i in range(len(eigenvalues))]
        
        # Pourcentages d'inertie
        pourcentages = (eigenvalues / self.inertie_totale_reelle) * 100
        
        ax.bar(dimensions, pourcentages, color='steelblue', alpha=0.7)
        ax.plot(dimensions, pourcentages, 'o-', color='darkblue', linewidth=2)
        
        # Ligne de seuil
        seuil = (1 / self.p / self.inertie_totale_reelle) * 100
        ax.axhline(y=seuil, color='red', linestyle='--', 
                   label=f'Seuil (1/p) = {seuil:.1f}%')
        
        ax.set_xlabel('Dimensions', fontsize=12)
        ax.set_ylabel('Percentage of explained variances', fontsize=12)
        ax.set_title('Scree plot', fontsize=14, fontweight='bold')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # Ajouter les valeurs sur les barres
        for i, (dim, pct) in enumerate(zip(dimensions, pourcentages)):
            ax.text(i, pct + 1, f'{pct:.1f}%', ha='center', fontsize=10)
        
        plt.tight_layout()
        plt.savefig(f'{output_dir}/01_scree_plot.png', dpi=300, bbox_inches='tight')
        plt.close()
        print("    01_scree_plot.png")
    
    def _plot_modalites_cos2(self, output_dir):
        """Plan factoriel des modalités coloré par cos²"""
        fig, ax = plt.subplots(figsize=(12, 10))
        
        # Coordonnées
        x = self.coord_modalites.iloc[:, 0]
        y = self.coord_modalites.iloc[:, 1]
        
        # Cos² total (somme des deux premières dimensions)
        cos2_total = (self.cos2_modalites.iloc[:, 0] + 
                      self.cos2_modalites.iloc[:, 1])
        
        # Scatter plot
        scatter = ax.scatter(x, y, c=cos2_total, s=100, 
                            cmap='RdYlBu_r', alpha=0.7, edgecolors='black')
        
        # Labels des modalités
        for idx, label in enumerate(self.coord_modalites.index):
            ax.annotate(label, (x.iloc[idx], y.iloc[idx]), 
                       fontsize=9, ha='right')
        
        # Centre de gravité
        ax.axhline(y=0, color='gray', linestyle='--', linewidth=0.8, alpha=0.5)
        ax.axvline(x=0, color='gray', linestyle='--', linewidth=0.8, alpha=0.5)
        
        # Colorbar
        cbar = plt.colorbar(scatter, ax=ax)
        cbar.set_label('cos²', fontsize=12)
        
        # Pourcentages d'inertie
        # Utiliser l'inertie réelle calculée
        pct1 = (self.mca.eigenvalues_[0] / self.inertie_totale_reelle) * 100
        pct2 = (self.mca.eigenvalues_[1] / self.inertie_totale_reelle) * 100
        
        ax.set_xlabel(f'Dim 1 ({pct1:.1f}%)', fontsize=12)
        ax.set_ylabel(f'Dim 2 ({pct2:.1f}%)', fontsize=12)
        ax.set_title('Variable categories - MCA (cos²)', fontsize=14, fontweight='bold')
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(f'{output_dir}/02_modalites_cos2.png', dpi=300, bbox_inches='tight')
        plt.close()
        print("    02_modalites_cos2.png")
    
    def _plot_modalites_contrib(self, output_dir):
        """Plan factoriel des modalités coloré par contributions"""
        fig, ax = plt.subplots(figsize=(12, 10))
        
        # Coordonnées
        x = self.coord_modalites.iloc[:, 0]
        y = self.coord_modalites.iloc[:, 1]
        
        # Contribution totale (somme des deux premières dimensions)
        contrib_total = (self.contrib_modalites.iloc[:, 0] + 
                        self.contrib_modalites.iloc[:, 1])
        
        # Scatter plot
        scatter = ax.scatter(x, y, c=contrib_total, s=100, 
                            cmap='YlOrRd', alpha=0.7, edgecolors='black')
        
        # Labels des modalités
        for idx, label in enumerate(self.coord_modalites.index):
            ax.annotate(label, (x.iloc[idx], y.iloc[idx]), 
                       fontsize=9, ha='right')
        
        # Centre de gravité
        ax.axhline(y=0, color='gray', linestyle='--', linewidth=0.8, alpha=0.5)
        ax.axvline(x=0, color='gray', linestyle='--', linewidth=0.8, alpha=0.5)
        
        # Colorbar
        cbar = plt.colorbar(scatter, ax=ax)
        cbar.set_label('contrib (%)', fontsize=12)
        
        # Pourcentages d'inertie
        # Utiliser l'inertie réelle calculée
        pct1 = (self.mca.eigenvalues_[0] / self.inertie_totale_reelle) * 100
        pct2 = (self.mca.eigenvalues_[1] / self.inertie_totale_reelle) * 100
        
        ax.set_xlabel(f'Dim 1 ({pct1:.1f}%)', fontsize=12)
        ax.set_ylabel(f'Dim 2 ({pct2:.1f}%)', fontsize=12)
        ax.set_title('Variable categories - MCA (contributions)', fontsize=14, fontweight='bold')
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(f'{output_dir}/03_modalites_contrib.png', dpi=300, bbox_inches='tight')
        plt.close()
        print("    03_modalites_contrib.png")
    
    def _plot_contrib_modalites_dim1(self, output_dir):
        """Contributions des modalités à Dim 1"""
        fig, ax = plt.subplots(figsize=(10, 8))
        
        contrib = self.contrib_modalites.iloc[:, 0].sort_values(ascending=True)
        
        colors = ['red' if x > contrib.mean() else 'steelblue' for x in contrib]
        
        contrib.plot(kind='barh', ax=ax, color=colors, alpha=0.7)
        
        ax.set_xlabel('Contributions (%)', fontsize=12)
        ax.set_title('Contribution of variables to Dim-1', fontsize=14, fontweight='bold')
        ax.grid(True, alpha=0.3, axis='x')
        
        plt.tight_layout()
        plt.savefig(f'{output_dir}/04_contrib_modalites_dim1.png', dpi=300, bbox_inches='tight')
        plt.close()
        print("    04_contrib_modalites_dim1.png")
    
    def _plot_contrib_modalites_dim2(self, output_dir):
        """Contributions des modalités à Dim 2"""
        fig, ax = plt.subplots(figsize=(10, 8))
        
        contrib = self.contrib_modalites.iloc[:, 1].sort_values(ascending=True)
        
        colors = ['red' if x > contrib.mean() else 'steelblue' for x in contrib]
        
        contrib.plot(kind='barh', ax=ax, color=colors, alpha=0.7)
        
        ax.set_xlabel('Contributions (%)', fontsize=12)
        ax.set_title('Contribution of variables to Dim-2', fontsize=14, fontweight='bold')
        ax.grid(True, alpha=0.3, axis='x')
        
        plt.tight_layout()
        plt.savefig(f'{output_dir}/05_contrib_modalites_dim2.png', dpi=300, bbox_inches='tight')
        plt.close()
        print("    05_contrib_modalites_dim2.png")
    
    def _plot_individus_cos2(self, output_dir):
        """Plan factoriel des individus coloré par cos²"""
        fig, ax = plt.subplots(figsize=(12, 10))
        
        # Coordonnées
        x = self.coord_individus.iloc[:, 0]
        y = self.coord_individus.iloc[:, 1]
        
        # Cos² total
        cos2_total = (self.cos2_individus.iloc[:, 0] + 
                      self.cos2_individus.iloc[:, 1])
        
        # Scatter plot
        scatter = ax.scatter(x, y, c=cos2_total, s=80, 
                            cmap='viridis', alpha=0.6, edgecolors='black')
        
        # Labels des individus (seulement ceux bien représentés)
        seuil_cos2 = cos2_total.quantile(0.75)
        for idx in cos2_total[cos2_total > seuil_cos2].index:
            ax.annotate(str(idx), (x.loc[idx], y.loc[idx]), 
                       fontsize=8, alpha=0.7)
        
        # Centre de gravité
        ax.axhline(y=0, color='gray', linestyle='--', linewidth=0.8, alpha=0.5)
        ax.axvline(x=0, color='gray', linestyle='--', linewidth=0.8, alpha=0.5)
        
        # Colorbar
        cbar = plt.colorbar(scatter, ax=ax)
        cbar.set_label('cos²', fontsize=12)
        
        # Pourcentages d'inertie
        # Utiliser l'inertie réelle calculée
        pct1 = (self.mca.eigenvalues_[0] / self.inertie_totale_reelle) * 100
        pct2 = (self.mca.eigenvalues_[1] / self.inertie_totale_reelle) * 100
        
        ax.set_xlabel(f'Dim 1 ({pct1:.1f}%)', fontsize=12)
        ax.set_ylabel(f'Dim 2 ({pct2:.1f}%)', fontsize=12)
        ax.set_title('Individuals - MCA (cos²)', fontsize=14, fontweight='bold')
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(f'{output_dir}/06_individus_cos2.png', dpi=300, bbox_inches='tight')
        plt.close()
        print("    06_individus_cos2.png")
    
    def _plot_contrib_individus_dim1(self, output_dir):
        """Contributions des individus à Dim 1"""
        fig, ax = plt.subplots(figsize=(12, 6))
        
        contrib = self.contrib_individus.iloc[:, 0].sort_values(ascending=False).head(20)
        
        colors = ['red' if x > contrib.mean() else 'steelblue' for x in contrib]
        
        contrib.plot(kind='bar', ax=ax, color=colors, alpha=0.7)
        
        ax.set_ylabel('Contributions (%)', fontsize=12)
        ax.set_xlabel('Individuals', fontsize=12)
        ax.set_title('Contribution of individuals to Dim-1 (Top 20)', 
                    fontsize=14, fontweight='bold')
        ax.grid(True, alpha=0.3, axis='y')
        plt.xticks(rotation=45)
        
        plt.tight_layout()
        plt.savefig(f'{output_dir}/07_contrib_individus_dim1.png', dpi=300, bbox_inches='tight')
        plt.close()
        print("    07_contrib_individus_dim1.png")
    
    def _plot_contrib_individus_dim2(self, output_dir):
        """Contributions des individus à Dim 2"""
        fig, ax = plt.subplots(figsize=(12, 6))
        
        contrib = self.contrib_individus.iloc[:, 1].sort_values(ascending=False).head(20)
        
        colors = ['red' if x > contrib.mean() else 'steelblue' for x in contrib]
        
        contrib.plot(kind='bar', ax=ax, color=colors, alpha=0.7)
        
        ax.set_ylabel('Contributions (%)', fontsize=12)
        ax.set_xlabel('Individuals', fontsize=12)
        ax.set_title('Contribution of individuals to Dim-2 (Top 20)', 
                    fontsize=14, fontweight='bold')
        ax.grid(True, alpha=0.3, axis='y')
        plt.xticks(rotation=45)
        
        plt.tight_layout()
        plt.savefig(f'{output_dir}/08_contrib_individus_dim2.png', dpi=300, bbox_inches='tight')
        plt.close()
        print("    08_contrib_individus_dim2.png")
    
    def _plot_biplot(self, output_dir):
        """Biplot : individus + modalités"""
        fig, ax = plt.subplots(figsize=(14, 12))
        
        # Individus (en gris, petits)
        x_ind = self.coord_individus.iloc[:, 0]
        y_ind = self.coord_individus.iloc[:, 1]
        ax.scatter(x_ind, y_ind, c='lightgray', s=50, alpha=0.5, 
                  label='Individus', edgecolors='gray')
        
        # Modalités (en couleur, gros)
        x_mod = self.coord_modalites.iloc[:, 0]
        y_mod = self.coord_modalites.iloc[:, 1]
        
        # Colorier par variable
        colors = plt.cm.Set3(np.linspace(0, 1, len(self.variables_qualitatives)))
        
        for i, var in enumerate(self.variables_qualitatives):
            # Trouver les modalités de cette variable
            modalites_var = [m for m in self.coord_modalites.index if var in m]
            
            for mod in modalites_var:
                x_val = x_mod.loc[mod]
                y_val = y_mod.loc[mod]
                ax.scatter(x_val, y_val, c=[colors[i]], s=200, 
                          alpha=0.8, edgecolors='black', linewidths=2)
                ax.annotate(mod, (x_val, y_val), fontsize=10, 
                           fontweight='bold', ha='center')
        
        # Centre de gravité
        ax.axhline(y=0, color='black', linestyle='-', linewidth=1, alpha=0.3)
        ax.axvline(x=0, color='black', linestyle='-', linewidth=1, alpha=0.3)
        
        # Pourcentages d'inertie
        # Utiliser l'inertie réelle calculée
        pct1 = (self.mca.eigenvalues_[0] / self.inertie_totale_reelle) * 100
        pct2 = (self.mca.eigenvalues_[1] / self.inertie_totale_reelle) * 100
        
        ax.set_xlabel(f'Dim 1 ({pct1:.1f}%)', fontsize=12)
        ax.set_ylabel(f'Dim 2 ({pct2:.1f}%)', fontsize=12)
        ax.set_title('MCA - Biplot', fontsize=14, fontweight='bold')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(f'{output_dir}/09_biplot.png', dpi=300, bbox_inches='tight')
        plt.close()
        print("   09_biplot.png")
    
    def _plot_variables_eta2(self, output_dir):
        """Graphique des variables (η²)"""
        fig, ax = plt.subplots(figsize=(10, 8))
        
        # η² pour les deux premiers axes
        x = self.eta2.iloc[:, 0]
        y = self.eta2.iloc[:, 1]
        
        # Scatter plot
        ax.scatter(x, y, s=200, c='steelblue', alpha=0.7, edgecolors='black', linewidths=2)
        
        # Labels des variables
        for var in self.eta2.index:
            ax.annotate(var, (x.loc[var], y.loc[var]), 
                       fontsize=12, fontweight='bold', ha='center')
        
        # Lignes de référence
        ax.axhline(y=0.5, color='red', linestyle='--', linewidth=1, 
                  alpha=0.5, label='η² = 0.5')
        ax.axvline(x=0.5, color='red', linestyle='--', linewidth=1, alpha=0.5)
        
        # Pourcentages d'inertie
        # Utiliser l'inertie réelle calculée
        pct1 = (self.mca.eigenvalues_[0] / self.inertie_totale_reelle) * 100
        pct2 = (self.mca.eigenvalues_[1] / self.inertie_totale_reelle) * 100
        
        ax.set_xlabel(f'Dim 1 ({pct1:.1f}%)', fontsize=12)
        ax.set_ylabel(f'Dim 2 ({pct2:.1f}%)', fontsize=12)
        ax.set_title('Variables representation (η²)', fontsize=14, fontweight='bold')
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(f'{output_dir}/10_variables_eta2.png', dpi=300, bbox_inches='tight')
        plt.close()
        print("   10_variables_eta2.png")
    
    def generer_rapport_complet(self):
        """
        Génère un rapport complet de l'analyse
        """
        print("\n" + "=" * 80)
        print(" GÉNÉRATION DU RAPPORT COMPLET")
        print("=" * 80)
        
        # 1. Statistiques descriptives
        self.statistiques_descriptives()
        
        #2. Test d'indépendance
        self.tester_independance()

        # 3. ACM
        self.effectuer_acm()
        
        # 4. Analyse des valeurs propres
        self.analyser_valeurs_propres()
        
        # 5. Contributions
        self.calculer_contributions()
        
        # 6. Cos²
        self.calculer_cos2()
        
        # 7. η²
        self.calculer_eta2()
        
        # 8. Interprétation des axes
        self.interpreter_axes(n_axes=2)
        
        # 9. Graphiques
        self.creer_tous_les_graphiques()
        
        print("\n" + "=" * 80)
        print(" ANALYSE TERMINÉE")
        print("=" * 80)
        print("\n Les résultats sont prêts :")
        print("   - Graphiques dans le dossier 'graphiques_acm/'")
        print("   - Résultats affichés dans la console")

# ============================================================================
# UTILISATION
# ============================================================================

if __name__ == "__main__":
    
    print(" ANALYSE DES CORRESPONDANCES MULTIPLES (ACM) ")
    
    # 1. CHARGER LES DONNÉES
    df = pd.read_csv('smoke.csv')
    
    # 2. DÉFINIR LES VARIABLES 
    variables_qualitatives = [
        'smoker', 'ban', 'education', 'gender'
    ]
    
    variable_quantitative = 'age'  
    
    # 3. CRÉER L'OBJET D'ANALYSE
    acm = ACMAnalysis(
        data=df,
        variables_qualitatives=variables_qualitatives,
        variable_quantitative=variable_quantitative
    )
    
    # 4. DISCRÉTISER LA VARIABLE QUANTITATIVE 
    acm.discretiser_variable_quantitative(
        n_classes=3,
        labels=['18-38', '38-58', '58+']
    )
    
    # 5. LANCER L'ANALYSE COMPLÈTE
    acm.generer_rapport_complet()