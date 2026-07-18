
# this file contains functions used in the analyses, mostly related to UKB data

#---------------------------------------------------------------
import numpy as np
import pandas as pd

from sklearn.cluster import KMeans
from sklearn.preprocessing import LabelEncoder

import json
import pickle

#---------------------------------------------------------------

def get_shuffled_df_both_emb(both_emb_fullname):
    with open(both_emb_fullname, 'r') as f_both_emb:
        tmp_both_emb_dic = json.load(f_both_emb)
    df_both_emb = pd.DataFrame(tmp_both_emb_dic).T
    df_both_emb = df_both_emb.sample(frac=1)  #  shuffle the rows so the nsh ones are distributed among the controls
    
    # also rename the columns from i to fi
    tmpdic = {}
    for i in range(df_both_emb.shape[1]):
        tmpdic[i] = f'f{i}' 
    df_both_emb.rename(columns=tmpdic, inplace=True)

    return df_both_emb
#---------------------------------------------------------------

def emb_cluster(df_both_emb, max_num_c, min_c_size_to_include, random_state=None):
    emb_size = df_both_emb.shape[1]
    vecs = df_both_emb.to_numpy()
    df_emb_clusters = df_both_emb.copy()

    label_encoder = LabelEncoder()

    num_C = 0    # initialise the actual number of clusters to 0 and increment whenever a cluster is added
    tau = 2
    for mode in range(     1    ):
        for n_clusters in range(2, max_num_c + 1):
            if(random_state == None):
                kmeans = KMeans(n_clusters = n_clusters).fit(vecs)
            else:
                kmeans = KMeans(n_clusters = n_clusters, random_state=random_state).fit(vecs)

            distict_labels = list(set(kmeans.labels_))   # just in case the nu,ber of actual clusters is less than n_clusters
            tmp_actual_n_clusters = len(distict_labels)
            assert tmp_actual_n_clusters > 1, f"tmp_actual_n_clusters must be > 1"
            assert tmp_actual_n_clusters == n_clusters, f"although it is fine in general, in order to be more strict, it is picked up that the actual number of clusters {tmp_actual_n_clusters} is not equal n_clusters {n_clusters}"
            if(tmp_actual_n_clusters == 2):
                k = 0  # for consistency with th else branch, we use almost the same code although not necessary
                tmp_label = distict_labels[k]
                if(mode==0):
                    xk = label_encoder.fit_transform( kmeans.labels_ ==  tmp_label)
                else:
                    xk = label_encoder.fit_transform( kmeans.labels_ ==  tmp_label)
                    xk = (xk + 0.1) * np.linalg.norm( (vecs[:, :emb_size] - kmeans.cluster_centers_[k]), axis=1 )
                
                if(np.sum(xk) > min_c_size_to_include ):
                    df_emb_clusters[ f'm{mode}_c_{n_clusters},{tmp_label}' ] = xk * 1.0  # NOTE: use n_cluster not the actual one for unique column names, i.e. to avoid 'overwriting the same column, just in case it may might happen
                    num_C += 1
            else:
                for k in range(tmp_actual_n_clusters):  
                    tmp_label = distict_labels[k]
                    if(mode==0):
                        xk = (label_encoder.fit_transform( kmeans.labels_ ==  tmp_label)) 
                    else:
                        xk = (label_encoder.fit_transform( kmeans.labels_ ==  tmp_label)) 
                        xk = (xk + 0.1) * np.linalg.norm( (vecs[:, :emb_size] - kmeans.cluster_centers_[k]) ** 2, axis=1 ) 
                    
                    if(np.sum(xk) > min_c_size_to_include ):
                        df_emb_clusters[ f'm{mode}_c_{n_clusters},{tmp_label}' ] = xk * 1.0 # additional * 1.0 to make is float- Also NOTE: use n_cluster not the actual one for unique column names, i.e. to avoid 'overwriting the same column, just in case it may might happen
                        num_C += 1

    df_emb_clusters.index = pd.to_numeric(df_emb_clusters.index)

    return df_emb_clusters, num_C
#---------------------------------------------------------------

def get_df_ukb(df, include_qual, include_smoking_status, include_alcohol_status, include_alcohol_freq,
                   include_gpcs, include_bmi, include_pdff, limit_donors_to_those_with_pdff, include_ipaq, include_serial_no, serial_no_fullname, include_vol, include_iron_ct1=False):
    
    ukbvar_list =  [       
                    'p21003_i0',  # age attended assessment centre
                    'p31'         # sex
                    ] 

    if(include_qual):
        ukbvar_list.append('p6138_i0')

    if(include_smoking_status):
        ukbvar_list.append('p20116_i0')

    if(include_alcohol_status):
        ukbvar_list.append('p20117_i0')

    if(include_alcohol_freq):
        ukbvar_list.append('p1558_i0')

    if(include_gpcs):
        ukbvar_list = ukbvar_list + [ 'p22009_a1', 'p22009_a2', 'p22009_a3', 'p22009_a4', 'p22009_a5', 
                                    ]
    if(include_bmi):
        ukbvar_list.append('p21001_i0')

    if(include_pdff or limit_donors_to_those_with_pdff):
        ukbvar_list.append('p40061_i2')
    if(include_iron_ct1):
        ukbvar_list.append('p40062_i2')

    if(include_ipaq):
        ukbvar_list.append('p22032_i0')

    if(include_vol):
        ukbvar_list.append('p21080_i2')


    df_ukbvars = df[ ukbvar_list ].copy()
    print( f"df_ukbvars.shape before dropping na = {df_ukbvars.shape}" )
    df_ukbvars = df_ukbvars.dropna()
    print( f"df_ukbvars.shape after  dropping na = {df_ukbvars.shape}" )

    # ---- deal with categorical fields -------

    label_encoder = LabelEncoder()

    if(include_gpcs):
        df_ukbvars.rename(columns={'p22009_a1': 'gpc1', 'p22009_a2': 'gpc2', 'p22009_a3': 'gpc3', 'p22009_a4': 'gpc4', 'p22009_a5': 'gpc5'
                                }, inplace=True)

    if(include_qual):
        # qualification (highest qualification), hopefully
        print('------ qual -------')
        print(set(df_ukbvars['p6138_i0'].values))

        df_ukbvars['qual']  = 0.0 # dummy

        df_ukbvars.loc[df_ukbvars['p6138_i0'] == 'Prefer not to answer', 'qual'] = np.nan 
        print('before drpping no answers of qual: ', len(df_ukbvars))
        df_ukbvars = df_ukbvars.dropna()
        print(' after drpping no answers of qual: ', len(df_ukbvars))

        for row_index in df_ukbvars.index.tolist():
            tmp_text = df_ukbvars.loc[row_index, 'p6138_i0']

            if( tmp_text.find('Other professional qualifications eg: nursing, teaching') != -1 ):
                df_ukbvars.loc[row_index , 'qual'] = 6
            elif( tmp_text.find('College or University degree') != -1 ):
                df_ukbvars.loc[row_index , 'qual'] = 5
            elif( tmp_text.find('A levels/AS levels or equivalent') != -1 ):
                df_ukbvars.loc[row_index , 'qual'] = 4
            elif( tmp_text.find('O levels/GCSEs or equivalent') != -1 ):
                df_ukbvars.loc[row_index , 'qual'] = 3
            elif( tmp_text.find('CSEs or equivalent') != -1 ):
                df_ukbvars.loc[row_index , 'qual'] = 2
            elif( tmp_text.find('NVQ or HND or HNC or equivalent') != -1 ):
                df_ukbvars.loc[row_index , 'qual'] = 1
            elif( tmp_text.find('None of the above') != -1 ):
                df_ukbvars.loc[row_index , 'qual'] = 0
            else:
                print(tmp_text, "<<<<<<<<<<<<<<<<<<<<<<<<<<<<<")
                break

        print( df_ukbvars[ ['p6138_i0', 'qual']  ].head(15) )

    # assessment age has no missing vals
    print('------ age -------')
    print(set(df_ukbvars['p21003_i0'].values))
    df_ukbvars['age'] = pd.to_numeric( df_ukbvars['p21003_i0'], errors='coerce') 
    df_ukbvars['age'] = df_ukbvars['age'].astype(float)
    print(set(df_ukbvars['age'].values))

    # sex  (fortunately has only two values with no None)
    print('------ sex -------')
    print(set(df_ukbvars['p31'].values))
    df_ukbvars['sex']  =  label_encoder.fit_transform(df_ukbvars['p31'])
    df_ukbvars['sex']  =  df_ukbvars['sex'].astype(float)
    print( f"sex code example: {df_ukbvars['p31'].values[0]} --> {df_ukbvars['sex'].values[0]}" )

    # BMI has no or little missing vals--> to resolve this enA
    if(include_bmi):
        print('------ bmi -------')
        print(set(df_ukbvars['p21001_i0'].values))
        df_ukbvars['bmi'] = pd.to_numeric( df_ukbvars['p21001_i0'], errors='coerce') 
        df_ukbvars['bmi'] = df_ukbvars['bmi'].astype(float)
        print(set(df_ukbvars['bmi'].values))

    if(include_pdff):
        #pdff, just to rename for convenience
        df_ukbvars.rename(columns={'p40061_i2': 'pdff'}, inplace=True)
    if(include_iron_ct1):
        #iron_ct1, just to rename for convenience
        df_ukbvars.rename(columns={'p40062_i2': 'iron_ct1'}, inplace=True)

    if(include_vol):
        #vol, just to rename for convenience
        df_ukbvars.rename(columns={'p21080_i2': 'vol'}, inplace=True)


    # ---------------
    if(include_smoking_status):
        # smoking status: {'Never', 'Prefer not to answer', 'Current', nan, 'Previous'}
        print('------ smoking -------')
        print(set(df_ukbvars['p20116_i0'].values))
        df_ukbvars.loc[df_ukbvars['p20116_i0'] == 'Prefer not to answer', 'p20116_i0'] = np.nan  
        df_ukbvars = df_ukbvars.dropna()

        df_ukbvars['smoking'] = 0.0  # for 'Never'
        df_ukbvars.loc[ df_ukbvars['p20116_i0'] == 'Previous' , 'smoking'  ] = 1.0
        df_ukbvars.loc[ df_ukbvars['p20116_i0'] == 'Current'  , 'smoking'  ] = 2.0
        print( df_ukbvars[ ['p20116_i0', 'smoking'] ].head(7) )


    if(include_alcohol_status):
        # alcohol drinking status: {'Never', 'Prefer not to answer', 'Current', nan, 'Previous'}
        print('------ alcohol and alcohol freq-------')
        print(set(df_ukbvars['p20117_i0'].values))
        df_ukbvars.loc[df_ukbvars['p20117_i0'] == 'Prefer not to answer', 'p20117_i0'] = np.nan  
        df_ukbvars = df_ukbvars.dropna()

        df_ukbvars['alcohol'] = 0.0 # for 'Never'
        df_ukbvars.loc[ df_ukbvars['p20117_i0'] == 'Previous' , 'alcohol'  ] = 1.0
        df_ukbvars.loc[ df_ukbvars['p20117_i0'] == 'Current'  , 'alcohol'  ] = 2.0
        print( df_ukbvars[ ['p20117_i0', 'alcohol'] ].head(7) )



    if(include_alcohol_freq):
        print(set(df_ukbvars['p1558_i0'].values))
        df_ukbvars.loc[df_ukbvars['p1558_i0'] == 'Prefer not to answer', 'p1558_i0'] = np.nan  
        df_ukbvars = df_ukbvars.dropna()

        df_ukbvars['alcohol_freq'] = 0.0 # for 'Never'
        df_ukbvars.loc[ df_ukbvars['p1558_i0'] == 'Special occasions only'  , 'alcohol_freq'  ] = 1.0
        df_ukbvars.loc[ df_ukbvars['p1558_i0'] == 'One to three times a month'  , 'alcohol_freq'  ] = 2.0
        df_ukbvars.loc[ df_ukbvars['p1558_i0'] == 'Once or twice a week'  , 'alcohol_freq'  ] = 3.0
        df_ukbvars.loc[ df_ukbvars['p1558_i0'] == 'Three or four times a week'  , 'alcohol_freq'  ] = 4.0
        df_ukbvars.loc[ df_ukbvars['p1558_i0'] == 'Daily or almost daily'  , 'alcohol_freq'  ] = 5.0
        print( df_ukbvars[ ['p1558_i0', 'alcohol_freq'] ].head(20) )


    if(include_ipaq):
        # IPAQ activity has no missing value : {'moderate', 'high', 'low'}
        print('------ IPAQ -------')
        print(set(df_ukbvars['p22032_i0'].values))
        df_ukbvars['ipaq']                                                = 0.0 # dummy
        df_ukbvars.loc[ df_ukbvars['p22032_i0'] == 'low'       , 'ipaq' ] = 1.0
        df_ukbvars.loc[ df_ukbvars['p22032_i0'] == 'moderate'  , 'ipaq' ] = 2.0
        df_ukbvars.loc[ df_ukbvars['p22032_i0'] == 'high'      , 'ipaq' ] = 3.0
        print( df_ukbvars[ ['p22032_i0', 'ipaq']  ].head(7) )


    # PLEASE NOTE that the new ukb vars are put before the previous ones for conveneince of indexing in the rest of the code:
    tmp_ukb_vars = [ 
                    'age', 
                    'sex'
                    ]

    if(include_qual):
        tmp_ukb_vars.append('qual')
        
    if(include_smoking_status):
        tmp_ukb_vars.append('smoking')

    if(include_alcohol_status):
        tmp_ukb_vars.append('alcohol')

    if(include_alcohol_freq):
        tmp_ukb_vars.append('alcohol_freq')

    if(include_gpcs):
        tmp_ukb_vars = tmp_ukb_vars + [
                                        'gpc1', 'gpc2', 'gpc3', 'gpc4', 'gpc5'
                                    ]
    if(include_bmi):
        tmp_ukb_vars.append('bmi')

    if(include_pdff):
        tmp_ukb_vars.append('pdff')
    if(include_iron_ct1):
        tmp_ukb_vars.append('iron_ct1')

    if(include_ipaq):
        tmp_ukb_vars.append('ipaq')
    if(include_vol):
        tmp_ukb_vars.append('vol')
    df_ukbvars  = df_ukbvars [ tmp_ukb_vars ]


    # finally, add MRI device serial no
    if(include_serial_no):
        df_dicom_info = pd.read_csv(serial_no_fullname)
        df_dicom_info = df_dicom_info.set_index('eid')['serial_no']
        print( 'df_dicom_info.shape = ', df_dicom_info.shape )
        print( f'ddf_ukbvars.shape before joining with df_dicom_info = {df_ukbvars.shape}')


        tmp_ukb_eids = list( df_ukbvars.index )
        tmp_dev_eids = list( df_dicom_info.index )
        print( len(tmp_ukb_eids), len(tmp_dev_eids) )
        diff1 = list(  set(tmp_dev_eids) - set(tmp_ukb_eids))
        print( len(diff1) )

        df_ukbvars = df_ukbvars.join(df_dicom_info, how='inner')
        print( f'ddf_ukbvars.shape  after joining with df_dicom_info = {df_ukbvars.shape}')
        print(set(df_ukbvars['serial_no'].values))
        print( f'ddf_ukbvars.shape before dropping na serial nos = {df_ukbvars.shape}')
        ddf_ukbvars = df_ukbvars.dropna()
        print( f'ddf_ukbvars.shape  after dropping na serial nos = {df_ukbvars.shape}')

        df_ukbvars['serial_no2']   = 0.0  #  for 41754
        df_ukbvars.loc[ df_ukbvars['serial_no'] == 141243 , 'serial_no2'  ] = 1.0
        df_ukbvars.loc[ df_ukbvars['serial_no'] == 141631 , 'serial_no2'  ] = 2.0
        df_ukbvars.loc[ df_ukbvars['serial_no'] == 141807 , 'serial_no2'  ] = 3.0
        print( df_ukbvars[ ['serial_no', 'serial_no2']  ].head(7) )
        df_ukbvars = df_ukbvars.drop('serial_no', axis=1)   # we drop this manually here because the others were left out previously (above) and this one is dealt with separately as it comes from a separate csv file
        df_ukbvars.rename(columns={'serial_no2': 'serial_no'}, inplace=True)
    
    return df_ukbvars
#---------------------------------------------------------------

def get_df_xy_with_standard_x(df_ukbvars, df_emb_clusters, _df_icd10_disease):
    df_xy = df_ukbvars.join(df_emb_clusters, how='inner').copy().astype(float)
    df_xy.columns = df_xy.columns.astype(str)  # this is because of the complaint by sk logist reg fit function

    df_xy = (df_xy - df_xy.mean()) / df_xy.std()   # IMPORTANT: note that that these are pandas mean and std and should work column-wise without need to mention axis like numpy- to double check hopefully

    print( f"df_xy.shape before adding icd10 codes (y vars) = {df_xy.shape}" )
    df_xy = df_xy.join(_df_icd10_disease, how='inner').copy().astype(float)
    print( f"df_xy.shape  after adding icd10 codes (y vars) = {df_xy.shape}" )

    return df_xy
#---------------------------------------------------------------

def get_df_xy_nash_and_all_data(both_emb_fullname, max_n_clusters, min_c_size_to_include, data_participant_csv_fullname, 
                                # white_olny,
                                include_qual, include_smoking_status, include_alcohol_status, include_alcohol_freq,
                                include_gpcs, include_bmi, include_pdff, limit_donoros_to_those_with_pdff, include_ipaq, 
                                include_serial_no, serial_no_fullname,
                                disease_cases_fullname, random_features_for_test, include_vol, include_iron_ct1=False):

    # 1- read the embedding and see its pca and variances
    df_both_emb = get_shuffled_df_both_emb(both_emb_fullname)
    num_f = df_both_emb.shape[1] # number of features does not include the number of clusters that may be added 
    assert num_f == 128 or num_f== 512, f"for now, based on the current resnet model, num_f is expected to be either 128 or 512 but {num_f} was observed!"

    if(random_features_for_test):
        df_both_emb.iloc[:, :] = np.random.randn(df_both_emb.shape[0] * df_both_emb.shape[1]).reshape( df_both_emb.shape[0] , df_both_emb.shape[1] )
        print('*********** df_both_emb values were replaced with random values ***********')
    # -------------------------

    # Now, add embedding clusters
    df_emb_clusters, num_C = emb_cluster(df_both_emb, max_n_clusters, min_c_size_to_include)
    df_both_emb = None

    print( f"num_C = {num_C}" )
    print( df_emb_clusters.shape )
    # -------------------------

    # 2- read the data participants csv, clean and pre-process
    df = pd.read_csv(data_participant_csv_fullname)
    df.set_index('eid',inplace=True)
    print(df.shape)
    # -------------------------

    df_ukbvars = get_df_ukb(df, include_qual = include_qual, include_smoking_status = include_smoking_status, include_alcohol_status = include_alcohol_status, include_alcohol_freq = include_alcohol_freq,
                                include_gpcs=include_gpcs, include_bmi=include_bmi, include_pdff=include_pdff, limit_donors_to_those_with_pdff=limit_donoros_to_those_with_pdff, 
                                include_ipaq=include_ipaq, include_serial_no=include_serial_no, serial_no_fullname = serial_no_fullname, include_vol=include_vol, include_iron_ct1=include_iron_ct1)

    print(f'final df_ukbvars.shape = {df_ukbvars.shape}')
    num_ukbvars = df_ukbvars.shape[1]   # so, it includes serial_no (if it is also there)
    # -------------------------

    f_eids = open(disease_cases_fullname, 'rb')
    disease_cases = pickle.load(f_eids)

    # we only consider one disease here
    _df_icd10_disease = pd.DataFrame(index=df.index)
    _, _eid_list, _  = disease_cases['proxynash_inclusion_exclusion_lists']

    _df_icd10_disease['proxynash_inclusion_exclusion_lists'] = 0.0
    _df_icd10_disease.loc[ _eid_list, 'proxynash_inclusion_exclusion_lists' ] = 1.0
    num_y = 1
    print( f"num_y = {num_y}" )

    df_xy = get_df_xy_with_standard_x(df_ukbvars, df_emb_clusters, _df_icd10_disease)
    num_x = num_ukbvars + num_f + num_C   
    assert num_x + num_y == df_xy.shape[1], f"since icd10s have been added, expected num_x + num_y ({num_x + num_y}) be equal to df_xy.shape[1] ({df_xy.shape[1]})"
    df_ukbvars = None
    # -------------------------

    return df_xy, num_ukbvars, num_f, num_C, num_x, num_y

#---------------------------------------------------------------