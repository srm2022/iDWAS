
# this file contains functions used in the analyses, mostly related to our statistical analyses

#---------------------------------------------------------------
import numpy as np
import statsmodels.api as sm 
from sklearn.metrics import log_loss
from scipy.stats import chi2

#---------------------------------------------------------------
def llnull_sklearn(y):
    """
    Compute the null model (intercept-only) log-likelihood using sklearn's log_loss.
    Works whether y is a pandas Series, 1-col DataFrame, or numpy array.
    """
    # Convert y to 1D float array
    y = np.asarray(y).ravel().astype(float)

    # Calculate mean predicted probability
    p = y.mean()

    # Create constant prediction array
    yhat_null = np.full(y.shape[0], p, dtype=float)

    # log_loss returns positive NLL, so negate it to get log-likelihood
    return log_loss(y, yhat_null, normalize=False)
#---------------------------------------------------------------

def my_pval(ll_old, ll_new, degfree):
    lr_stat = 2 * (ll_old - ll_new)
    if ( lr_stat < 0 ):
        lr_stat = 0
        pval    = 1  # NOTE: 1 not 0 !
    else:
        pval = chi2.sf(lr_stat, degfree)  # NOTE that the lr_stat must be based on the SUM of the per-sample log_loss values NOT their mean, hence when using log_loss function, the normalize parameter MUST be False
        assert 0 <= pval and pval <= 1, f"pval {pval} must be in the [0,1] range!"  
    return pval

#---------------------------------------------------------------

def my_lr_test(ll_base, ll_full, degfree, assert_full_is_better = True):
    # pval
    pval = my_pval(ll_base, ll_full, degfree)
    if(pval == 0):
        _log10_lr_pval = 323  # because I noticed 1e-323 is stored but 1e-324 underflows to 0
    else:
        _log10_lr_pval = -np.log10(pval)
    
    # explained var improvement
    relative_loss_reduction = 1 - ll_full / ll_base
    if(assert_full_is_better):
        assert 0 <= relative_loss_reduction and relative_loss_reduction <= 1, f"relative_loss_reduction ({relative_loss_reduction}) must be in the range [0,1]"

    return _log10_lr_pval, relative_loss_reduction
#---------------------------------------------------------------

def sm_improved(x_base, x_full, y, ll_null=None, ll_base=None, degfree=None, assert_full_is_better=True):  # IMPORTANT: x_full must include both base and the new vars
    assert x_full.ndim == 2 , f"expected x_full.ndim == 2"
    assert str(y.dtype)[:5] == "float", f"y.dtype must be float but is {y.dtype}"

    if(ll_null == None):
        ll_null = log_loss(y, np.full_like(y, y.mean()), normalize=False)
        assert ll_null == llnull_sklearn(y), f"error: inconsistency: ll_null={ll_null} but llnull_sklearn returns {llnull_sklearn(y)}"

    if(ll_base == None):
        assert x_base is not None  and  x_base.ndim == 2 , f"expected x_base is not None  and  x_base.ndim == 2"
        assert x_base.shape[1] < x_full.shape[1], f"Expected x_base.shape[1] ({x_base.shape[1] })  <  x_full.shape[1] ({x_full.shape[1] })"
    
        x_base_with_const = sm.add_constant(x_base)
        model_base = sm.GLM(y, x_base_with_const, family=sm.families.Binomial()).fit()
        y_pred_prob_base = model_base.predict( x_base_with_const )
        ll_base = log_loss(y, y_pred_prob_base, normalize=False)
        assert np.isclose(ll_base, -model_base.llf), f'expected np.isclose(ll_base, -model_base.llf)'

        degfree = x_full.shape[1] - x_base.shape[1] 
    else:
        assert x_base == None, f'expected x_base == None, because ll_base is given'
        assert degfree != None, f'expected degfree != None, because ll_base is given instead of x_base'

    x_full_with_const = sm.add_constant(x_full)
    model_full = sm.GLM(y, x_full_with_const, family=sm.families.Binomial()).fit()
    # model =      sm.GLM(y, x_full_with_const, family=sm.families.Binomial(link=links.Logit())).fit() 
    y_pred_prob_full = model_full.predict( x_full_with_const )
    ll_full = log_loss(y, y_pred_prob_full, normalize=False)
    assert np.isclose(ll_full, -model_full.llf), f'expected: np.isclose(ll_full, -model_full.llf) but they are {ll_full} and {-model_full.llf}, respectively'

    _log10_lr_pval, relative_loss_reduction = my_lr_test(ll_base=ll_base, ll_full=ll_full, degfree=degfree, assert_full_is_better=assert_full_is_better)
    pR2_base = 1 - ll_base / ll_null
    pR2_full = 1 - ll_full / ll_null
    I_R2 = (pR2_full - pR2_base) / pR2_base   # which equals (ll_base - ll_full) / (ll_null - ll_base)

    return ll_null, ll_base, ll_full, _log10_lr_pval, relative_loss_reduction, pR2_base, pR2_full, I_R2

#---------------------------------------------------------------

def sm_improved_variation_glm_pre_calc_base(ll_base, x_base_shape_1, x_full, y, assert_full_is_better=True):  # IMPORTANT: x_full must include both base and the new vars
    assert x_full.ndim == 2 , f"x.ndim must be 2 when using sk learn here"
    assert str(y.dtype)[:5] == "float", f"y.dtype must be float but is {y.dtype}"
    assert ll_base > 0, f'expected: ll_base > 0'

    x_full_with_const = sm.add_constant(x_full)
    model_full = sm.GLM(y, x_full_with_const, family=sm.families.Binomial()).fit()

    coef_full = model_full.params
    pval_full = model_full.pvalues
        
    # calculate ll_full
    ll_full = -model_full.llf # NOTE THAT LOGG LOSS IS DEFINED BAESED ON LOG in base 2 NOT in base 10

    minus_log10_llr_pval, pr2_imprv = my_lr_test(ll_base=ll_base, ll_full=ll_full, degfree= x_full.shape[1] - x_base_shape_1, assert_full_is_better=assert_full_is_better )

    return minus_log10_llr_pval, pr2_imprv, coef_full, pval_full
#---------------------------------------------------------------

def sm_improved_variation_glm(x_base, x_full, y, assert_full_is_better=True):  # IMPORTANT: x_full must include both base and the new vars
    assert x_base.ndim == 2  and  x_full.ndim == 2 , f"x.ndim must be 2 when using sk learn here"
    assert str(y.dtype)[:5] == "float", f"y.dtype must be float but is {y.dtype}"
    assert x_full.shape[1] > x_base.shape[1], f"Expected _full.shape[1] ({x_full.shape[1] })  >  x_base.shape[1] ({x_base.shape[1] })"


    x_base_with_const = sm.add_constant(x_base)
    x_full_with_const = sm.add_constant(x_full)

    model_base = sm.GLM(y, x_base_with_const, family=sm.families.Binomial()).fit()
    model_full = sm.GLM(y, x_full_with_const, family=sm.families.Binomial()).fit()

    coef_base = model_base.params
    pval_base = model_base.pvalues
    coef_full = model_full.params
    pval_full = model_full.pvalues
        
    # calculate ll_base and ll_full
    ll_base = -model_base.llf 

    ll_full = -model_full.llf 

    degfree = x_full.shape[1] - x_base.shape[1]  # Number of predictors, excluding intercept

    ll_null = log_loss(y, np.full_like(y, y.mean()), normalize=False)
    assert ll_null == llnull_sklearn(y), "error: inconsistency with llnull_sklearn"

    print( f'll_null = {ll_null}, ll_base = {ll_base}, ll_full = {ll_full}' )
    
    minus_log10_llr_pval, pr2_imprv = my_lr_test(ll_base=ll_base, ll_full=ll_full, degfree=degfree, assert_full_is_better=assert_full_is_better)

    return minus_log10_llr_pval, pr2_imprv, coef_base, pval_base, coef_full, pval_full

#---------------------------------------------------------------



