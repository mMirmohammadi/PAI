"""Solution."""
import numpy as np
from scipy.optimize import fmin_l_bfgs_b
from scipy.stats import norm
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, Matern, DotProduct, WhiteKernel
from sklearn.base import clone


# global variables
DOMAIN = np.array([[0, 10]])  # restrict \theta in [0, 10]
SAFETY_THRESHOLD = 4  # threshold, upper bound of SA
STD_OBJECTIVE = 0.15 # aleatoric uncertainty of f
STD_CONSTRAINT = 0.0001 # aleatoric uncertainty of v
CONFIDENCE_LEVEL = 0.99 # for safe exploration

# TODO: implement a self-contained solution in the BOAlgorithm class.
# NOTE: main() is not called by the checker.
class BOAlgorithm():
    def __init__(self):
        """Initializes the algorithm with a parameter configuration."""
        # TODO: Define all relevant class members for your BO algorithm here.
        self.f_kernel_candidates = [
            Matern(nu=2.5),
            0.5 * RBF(length_scale=10, length_scale_bounds='fixed'),
            0.5 * RBF(length_scale=1, length_scale_bounds='fixed'),
            0.5 * RBF(length_scale=0.5, length_scale_bounds='fixed')
        ]
        self.v_kernel_candidates = [
            DotProduct(sigma_0=0) + Matern(nu=2.5),
            DotProduct(sigma_0=0) + np.sqrt(2) * RBF(length_scale=10, length_scale_bounds='fixed'),
            DotProduct(sigma_0=0) + np.sqrt(2) * RBF(length_scale=1, length_scale_bounds='fixed'),
            DotProduct(sigma_0=0) + np.sqrt(2) * RBF(length_scale=0.5, length_scale_bounds='fixed')
        ]
        
        self.option_f = 0
        self.option_v = 3
        self.f_gp = GaussianProcessRegressor(
                        kernel= self.f_kernel_candidates[self.option_f] + \
                                WhiteKernel(STD_OBJECTIVE**2, noise_level_bounds = 'fixed'), 
                        alpha=1e-10, n_restarts_optimizer=3, normalize_y=True)
        # since the prior mean of v is 4, we fit a gp to c = v-4 which has prior mean 0
        self.c_gp = GaussianProcessRegressor(
                        kernel= self.v_kernel_candidates[self.option_v] + \
                                WhiteKernel(STD_CONSTRAINT**2, noise_level_bounds = 'fixed'), 
                        alpha=1e-10, n_restarts_optimizer=0, normalize_y=True)
        
        self.lambda_ = 5.0
        self.x_arr = []
        self.f_arr = [] # noisy observations of f
        self.c_arr = [] # noisy observations of v - 4
        
        
    def recommend_next(self):
        """
        Recommend the next input to sample.

        Returns
        -------
        recommendation: float
            the next point to evaluate
        """
        # TODO: Implement the function which recommends the next point to query
        # using functions f and v.
        # In implementing this function, you may use
        # optimize_acquisition_function() defined below.

        return self.optimize_acquisition_function()

    

    def optimize_acquisition_function(self):
        """Optimizes the acquisition function defined below (DO NOT MODIFY).

        Returns
        -------
        x_opt: float
            the point that maximizes the acquisition function, where
            x_opt in range of DOMAIN
        """

        def objective(x):
            return -self.acquisition_function(x)

        f_values = []
        x_values = []

        # Restarts the optimization 20 times and pick the best solution
        for _ in range(20):
            x0 = DOMAIN[:, 0] + (DOMAIN[:, 1] - DOMAIN[:, 0]) * \
                np.random.rand(DOMAIN.shape[0])
            result = fmin_l_bfgs_b(objective, x0=x0, bounds=DOMAIN,
                                   approx_grad=True)
            x_values.append(np.clip(result[0], *DOMAIN[0]))
            f_values.append(-result[1])

        ind = np.argmax(f_values)
        x_opt = x_values[ind].item()

        return x_opt

    def acquisition_function(self, x: np.ndarray):
        """Compute the acquisition function for x.

        Parameters
        ----------
        x: np.ndarray
            x in domain of f, has shape (N, 1)

        Returns
        ------
        af_value: np.ndarray
            shape (N, 1)
            Value of the acquisition function at x
        """
        x = np.atleast_2d(x)
        # TODO: Implement the acquisition function you want to optimize.
        # using lagrangian relaxation

        f = self.f_gp.predict(x)
        c, sigma_c = self.c_gp.predict(x, return_std=True)
        ucb_c = c + sigma_c * norm.ppf(CONFIDENCE_LEVEL)
        return f - self.lambda_ *  ucb_c

    def add_observation(self, x: float, f: float, v: float):
        """
        Add data points to the model.

        Parameters
        ----------
        x: float
            structural features
        f: float
            logP obj func
        v: float
            SA constraint func
        """
        # TODO: Add the observed data {x, f, v} to your model.
        # print('Adding x=', x)
        # print('x_arr', self.x_arr)
        # print('observation: ', x,f,v)
        self.x_arr.append(x)
        self.f_arr.append(f)
        self.c_arr.append(v-SAFETY_THRESHOLD)
        self.x_arr = np.array(self.x_arr).flatten().tolist()
        self.f_arr = np.array(self.f_arr).flatten().tolist()
        self.c_arr = np.array(self.c_arr).flatten().tolist()
        
        x_arr = np.array(self.x_arr)
        f_arr = np.array(self.f_arr)
        c_arr = np.array(self.c_arr)
        x_arr = x_arr.reshape((-1, 1))


        self.f_gp.fit(x_arr, f_arr)
        self.c_gp.fit(x_arr, c_arr)
        

    def get_optimal_solution(self):
        """
        Return x_opt that is believed to be the maximizer of f.

        Returns
        -------
        solution: float
            the optimal solution of the problem
        """
        # TODO: Return your predicted safe optimum of f.
        
        self.lambda_ = 10
        return self.optimize_acquisition_function()
        # x = np.linspace(0,10,10001).reshape(-1,1)
        # f = self.f_gp.predict(x)
        # c, std_c = self.c_gp.predict(x, return_std=True)
        # ucb_c = c + std_c * norm.ppf(0.995)
        # safe = ucb_c<=0
        # return x[safe][np.argmax(f[safe])]


       

    def plot(self, plot_recommendation: bool = True):
        """Plot objective and constraint posterior for debugging (OPTIONAL).

        Parameters
        ----------
        plot_recommendation: bool
            Plots the recommended point if True.
        """
        pass


# # ---
# # TOY PROBLEM. To check your code works as expected (ignored by checker).
# # ---

# def check_in_domain(x: float):
#     """Validate input"""
#     x = np.atleast_2d(x)
#     return np.all(x >= DOMAIN[None, :, 0]) and np.all(x <= DOMAIN[None, :, 1])


def f(x: float):
    """Dummy logP objective"""
    mid_point = DOMAIN[:, 0] + 0.5 * (DOMAIN[:, 1] - DOMAIN[:, 0])
    return - np.linalg.norm(x - mid_point, 2)


# def v(x: float):
#     """Dummy SA"""
#     return 4+np.sin(x) * ( / ())


def get_initial_safe_point():
    """Return initial safe point"""
    x_domain = np.linspace(*DOMAIN[0], 4000)[:, None]
    c_val = np.vectorize(v)(x_domain)
    x_valid = x_domain[c_val < SAFETY_THRESHOLD]
    np.random.seed(0)
    np.random.shuffle(x_valid)
    x_init = x_valid[0]

    return x_init


def main():
    """FOR ILLUSTRATION / TESTING ONLY (NOT CALLED BY CHECKER)."""
    # Init problem
    agent = BOAlgorithm()

    # Add initial safe point
    x_init = get_initial_safe_point()
    obj_val = f(x_init)
    cost_val = v(x_init)
    agent.add_observation(x_init, obj_val, cost_val)

    # Loop until budget is exhausted
    for j in range(20):
        # Get next recommendation
        x = agent.recommend_next()

        # Check for valid shape
        assert x.shape == (1, DOMAIN.shape[0]), \
            f"The function recommend_next must return a numpy array of " \
            f"shape (1, {DOMAIN.shape[0]})"

        # Obtain objective and constraint observation
        obj_val = f(x) + np.randn()
        cost_val = v(x) + np.randn()
        agent.add_observation(x, obj_val, cost_val)

    # Validate solution
    solution = agent.get_optimal_solution()
    assert check_in_domain(solution), \
        f'The function get_optimal_solution must return a point within the' \
        f'DOMAIN, {solution} returned instead'

    # Compute regret
    regret = (0 - f(solution))

    print(f'Optimal value: 0\nProposed solution {solution}\nSolution value '
          f'{f(solution)}\nRegret {regret}\nUnsafe-evals TODO\n')


if __name__ == "__main__":
    main()
