# %% [markdown]

# # Implementing a linear SVC Decoder of Neural Activity Patterns on Yann's data NDNF

# %%
import sys, os
import numpy as np
import pandas as pd
from pathlib import Path

os.chdir(r'C:\Users\laura.gonzalez\Programming\Lab-notebook\my_analysis')
sys.path.insert(0, os.getcwd())

sys.path += ['../physion/src'] # add src code directory for physion
import physion.utils.plot_tools as pt
from physion.analysis.read_NWB import Data, scan_folder_for_NWBfiles
from physion.analysis.episodes.build import EpisodeData
from utils_.General_overview_episodes import compute_high_arousal_cond

# For decoder
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.metrics import accuracy_score, confusion_matrix, ConfusionMatrixDisplay
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.svm import LinearSVC
from sklearn.pipeline import Pipeline

pt.set_style('manuscript')

#%% FUNCTIONS (utils_/decoding_methods.py)
from utils_.decoding_methods import plot_dataset_responses, plot_train_test_responses, \
        plot_accuracy, plot_accuracy_comb, plot_confusion_matrix, plot_hist, \
        get_X_y_data, get_X_y_data_sessions

# %%
# 5 natural images 
# 5 Natural Images, 20 trials each (in larger protocol)
datafolder = os.path.join(Path("C:/"),'Users','laura.gonzalez', 'DATA', 'In_Vivo_experiments','NDNF-old-protocol', 'NDNF-WT-Dec-2022','NWBs_rebuilt')
SESSIONS = scan_folder_for_NWBfiles(datafolder)
labels = ["Img 1", "Img 2", "Img 3", "Img 4", "Img 5"] 
protocol = 'Natural-Images-4-repeats'

# 10 Natural Images - 2 contrasts - 10 trials each 
#NDNF cells (1 session)
#datafolder = os.path.join(Path("E:/"), 'DATA', 'In_Vivo_experiments','10NatIm2contrasts', 'NDNF-Cre', 'NWBs') #1 file
#SESSIONS = scan_folder_for_NWBfiles(datafolder)
# filenames = [\
#     '2026_09_01-15-02-47',
#     ]
# SESSIONS = scan_folder_for_NWBfiles(datafolder, from_filenames=filenames)

#Pyr cells (3+3 sessions)
#datafolder = os.path.join(Path("E:/"), 'DATA', 'In_Vivo_experiments','10NatIm2contrasts', 'C57BL6J', 'NWBs') #3 files
#datafolder = os.path.join(Path("E:/"), 'DATA', 'In_Vivo_experiments','10NatIm2contrasts', 'Thy1GCaMP6s-NDNF-Cre', 'NWBs') #3 files
#SESSIONS = scan_folder_for_NWBfiles(datafolder)
# filenames = [\
#     '2026_08_31-15-08-11',
#     '2026_10_05-15-07-46',
#     '2026_10_06-11-07-43',
#     ]
# SESSIONS = scan_folder_for_NWBfiles(datafolder, from_filenames=filenames)
#labels = ["Img 1 c=0.5", "Img 1 c=1   ", 
#          "Img 2 c=0.5", "Img 2 c=1   ",
#          "Img 3 c=0.5", "Img 3 c=1   ",
#          "Img 4 c=0.5", "Img 4 c=1   ",
#          "Img 5 c=0.5", "Img 5 c=1   ",
#          "Img 6 c=0.5", "Img 6 c=1   ",
#          "Img 7 c=0.5", "Img 7 c=1   ",
#          "Img 8 c=0.5", "Img 8 c=1   ",
#          "Img 9 c=0.5", "Img 9 c=1   ",
#          "Img 10 c=0.5", "Img 10 c=1   "] 
#labels = ["Img 1","Img 2","Img 3","Img 4","Img 5", 
#         "Img 6", "Img 7", "Img 8", "Img 9" , "Img 10"] 


############################################################################
###############  DECODING WITHIN Natural Images ############################
############################################################################

#%% [markdown]
## Decoding within Natural Images


#%% [markdown]
## Linear SVC
#%%
index = 0
filename = SESSIONS['files'][index]
data = Data(filename, verbose=True, with_visual_stim=True)

protocol ='10NaturalImages-2contrasts-10repeats'

ep = EpisodeData(data, 
                protocol_name=protocol,
                quantities=['dFoF', 'running'])

y = np.array([f"{protocol}-{id}-{c}" for id,c in zip(getattr(ep, 'Image-ID'),getattr(ep, 'contrast'))])
#%%
index = 0
filename = SESSIONS['files'][index]
data = Data(filename, verbose=True, with_visual_stim=True)

protocol ='10NaturalImages-2contrasts-10repeats'

X, y = get_X_y_data(data, protocols = [protocol], substim=True, normed=True, state=None, label_key='Image-ID')

# 1. Train/Test Split
X_train, X_test, y_train, y_test = train_test_split(X, y,  
                        random_state=42, 
                        test_size=0.2, #80 trials for training, 20 for test
                        stratify=y) 

# Extract the 1D target arrays directly for scikit-learn compatibility
y_train_labels = y_train['Stim-ID']
y_test_labels = y_test['Stim-ID']

# 2. Build a Pipeline (Scales -> Reduces Dimensions -> Classifies)
pipeline = Pipeline([('scaler', StandardScaler()), 
                    ('pca', PCA(random_state=42)), 
                    ('classifier', LinearSVC(class_weight='balanced', 
                                            max_iter=10000, 
                                            random_state=42))])

# 3. Grid Search for Hyperparameters
param_grid = {'pca__n_components': [5, 10, 20, 30, 40, 50, 60], # Tests how many ROIs to keep principal components
            'classifier__C': [0.01, 0.1, 1, 10]}  # Tests different regularization strengths for SVM

gs = GridSearchCV(pipeline, 
                param_grid, 
                scoring='accuracy', 
                cv=5)
gs.fit(X_train, y_train_labels)

print("Best hyperparameters: ", gs.best_params_)
print("Cross-validation accuracy: ", gs.best_score_)

# 4. Test the optimal model on the untouched test set
best_model = gs.best_estimator_
y_pred = best_model.predict(X_test)

# Plot accuracy
score = accuracy_score(y_test_labels, y_pred)
chance = 1. / len(np.unique(y['Stim-ID']))
print(f"Test Set Accuracy: {score:.2f} (Chance: {chance:.2f})")
plot_accuracy(score, chance) 
cm = confusion_matrix(y_test_labels, y_pred, 
                    labels=np.unique(y['Stim-ID']),  
                    normalize='true') 

fig, ax = plot_confusion_matrix(cm, y, score, ax_scale=(10,10), labels=labels)
# %%
