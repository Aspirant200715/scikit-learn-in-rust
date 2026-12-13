//! A fixed number of incidents can imply very different rates. Change the
//! exposure for one group, refit, and export just three parameters per view.
use sklearn_rust::{
    Result, array,
    linear_model::{GlmOptions, PoissonRegressor},
};

fn main() -> Result<()> {
    let x = array![[0., 0.], [1., 0.], [0., 1.], [1., 1.]];
    let incidents = array![2., 12., 1., 4.];
    let probes = array![[0.2, 0.8], [0.9, 0.1], [1., 0.], [0., 1.], [0.5, 0.5]];
    let model = PoissonRegressor(GlmOptions {
        alpha: 0.,
        tol: 1e-10,
        ..Default::default()
    });
    println!(
        "export const rateChecks = {:?};",
        probes.outer_iter().map(|r| r.to_vec()).collect::<Vec<_>>()
    );
    println!("export const rates = [");
    for shifts in (10..=100).step_by(5) {
        let exposure = array![40., shifts as f64, 40., 40.];
        let fit = model.fit_with_sample_weight(&x, &(&incidents / &exposure), &exposure)?;
        // The unpenalized intercept matches the observed total count.
        let total = fit.predict(&x)?.dot(&exposure);
        assert!(fit.converged && (total - incidents.sum()).abs() < 1e-7);
        let params = [fit.intercept, fit.coef[0], fit.coef[1]];
        println!("[{params:?}, {:?}],", fit.predict(&probes)?.to_vec());
    }
    println!("];");
    Ok(())
}
