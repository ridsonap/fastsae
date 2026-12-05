# setup_numpyro_env(): which Python, which device and which pins are used, and how failures
# are reported. reticulate is mocked, so nothing is installed and no Python is needed.

# Records the reticulate calls of setup_numpyro_env() for a given platform
local_setup_mocks <- function(platform = list(sysname = "Linux", machine = "x86_64", has_nvidia = FALSE),
                              starter = "/usr/bin/python3.12", env_exists = FALSE,
                              env_python_version = "3.12.4", install_error = NULL,
                              activate_error = NULL, frame = parent.frame()) {
  calls <- new.env()
  local_mocked_bindings(
    .numpyro_platform = function() platform,
    .python_version = function(python) {
      if (identical(python, starter)) numeric_version("3.12.4") else numeric_version(env_python_version)
    },
    .env = frame
  )
  local_mocked_bindings(
    virtualenv_starter = function(version = NULL, ...) {
      calls$starter_version <- version
      starter
    },
    virtualenv_exists = function(envname = NULL, ...) env_exists,
    virtualenv_python = function(envname = NULL, ...) "/envs/r-numpyro-gpu/bin/python",
    virtualenv_create = function(envname = NULL, python = NULL, ...) {
      calls$created <- envname
      calls$python <- python
      invisible(envname)
    },
    virtualenv_install = function(envname = NULL, packages = NULL, ...) {
      if (!is.null(install_error)) stop(install_error)
      calls$packages <- packages
      invisible(NULL)
    },
    use_virtualenv = function(virtualenv = NULL, required = NULL) {
      if (!is.null(activate_error)) stop(activate_error)
      calls$activated <- virtualenv
      invisible(NULL)
    },
    condaenv_exists = function(envname = NULL, ...) env_exists,
    conda_python = function(envname = NULL, ...) "/conda/envs/r-numpyro-gpu/bin/python",
    conda_create = function(envname = NULL, ..., python_version = NULL) {
      calls$created <- envname
      calls$python_version <- python_version
      invisible(envname)
    },
    conda_install = function(envname = NULL, packages = NULL, ...) {
      if (!is.null(install_error)) stop(install_error)
      calls$packages <- packages
      invisible(NULL)
    },
    use_condaenv = function(condaenv = NULL, ...) {
      calls$activated <- condaenv
      invisible(NULL)
    },
    .package = "reticulate",
    .env = frame
  )
  calls
}

test_that("the virtualenv is built on a Python that the pinned jaxlib has wheels for", {
  skip_if_not_installed("reticulate", minimum_version = "1.31")
  calls <- local_setup_mocks()
  expect_true(suppressMessages(setup_numpyro_env(device = "cpu")))
  expect_equal(calls$starter_version, ">=3.10,<3.14")
  expect_equal(calls$python, "/usr/bin/python3.12")
  expect_true(all(c("jax==0.5.0", "jaxlib==0.5.0", "numpyro==0.19.0") %in% calls$packages))
  expect_equal(calls$activated, "r-numpyro-gpu")
})

test_that("the conda environment is created with a supported Python", {
  skip_if_not_installed("reticulate", minimum_version = "1.31")
  calls <- local_setup_mocks()
  expect_true(suppressMessages(setup_numpyro_env(method = "conda", device = "cpu")))
  expect_equal(calls$python_version, "3.12")
})

test_that("without a Python 3.10-3.13 nothing is created and install_python() is suggested", {
  skip_if_not_installed("reticulate", minimum_version = "1.31")
  calls <- local_setup_mocks(starter = NULL)
  expect_error(suppressMessages(setup_numpyro_env(device = "cpu")), "install_python")
  expect_null(calls$created)
})

test_that("an existing environment on an unsupported Python is reported, not reused", {
  skip_if_not_installed("reticulate", minimum_version = "1.31")
  calls <- local_setup_mocks(env_exists = TRUE, env_python_version = "3.14.0")
  expect_error(suppressMessages(setup_numpyro_env(device = "cpu")), "virtualenv_remove")
  expect_null(calls$packages)
})

test_that("an existing environment on a supported Python is updated", {
  skip_if_not_installed("reticulate", minimum_version = "1.31")
  calls <- local_setup_mocks(env_exists = TRUE, env_python_version = "3.11.9")
  expect_true(suppressMessages(setup_numpyro_env(device = "cpu")))
  expect_true("jax==0.5.0" %in% calls$packages)
})

test_that("device = 'auto' uses the CPU on Windows even with an NVIDIA GPU", {
  skip_if_not_installed("reticulate", minimum_version = "1.31")
  calls <- local_setup_mocks(platform = list(sysname = "Windows", machine = "x86-64", has_nvidia = TRUE))
  expect_true(suppressMessages(setup_numpyro_env(device = "auto")))
  expect_true("jax==0.5.0" %in% calls$packages)
  expect_false(any(grepl("cuda", calls$packages)))
})

test_that("device = 'auto' says why an NVIDIA GPU on Windows is not used", {
  win <- list(sysname = "Windows", machine = "x86-64", has_nvidia = TRUE)
  expect_message(dev <- .resolve_numpyro_device("auto", win), "WSL2")
  expect_equal(dev, "cpu")
  expect_no_message(.resolve_numpyro_device("auto", modifyList(win, list(has_nvidia = FALSE))))
  expect_no_message(.resolve_numpyro_device("cpu", win))
})

test_that("device = 'auto' uses CUDA on Linux with an NVIDIA GPU", {
  skip_if_not_installed("reticulate", minimum_version = "1.31")
  calls <- local_setup_mocks(platform = list(sysname = "Linux", machine = "x86_64", has_nvidia = TRUE))
  expect_true(suppressMessages(setup_numpyro_env(device = "auto")))
  expect_true("jax[cuda12]==0.5.0" %in% calls$packages)
})

test_that("CUDA outside Linux and Metal outside macOS stop before installing", {
  skip_if_not_installed("reticulate", minimum_version = "1.31")
  calls <- local_setup_mocks(platform = list(sysname = "Windows", machine = "x86-64", has_nvidia = TRUE))
  expect_error(suppressMessages(setup_numpyro_env(device = "cuda")), "WSL2")
  expect_error(suppressMessages(setup_numpyro_env(device = "metal")), "macOS")
  expect_null(calls$created)
})

test_that("an Intel Mac gets the last jax/jaxlib with macOS x86_64 wheels", {
  skip_if_not_installed("reticulate", minimum_version = "1.31")
  calls <- local_setup_mocks(platform = list(sysname = "Darwin", machine = "x86_64", has_nvidia = FALSE))
  expect_true(suppressMessages(setup_numpyro_env(device = "cpu")))
  expect_true(all(c("jax==0.4.34", "jaxlib==0.4.34") %in% calls$packages))
  expect_false("jax==0.5.0" %in% calls$packages)
})

test_that("a failed pip install names the Python and the platform", {
  skip_if_not_installed("reticulate", minimum_version = "1.31")
  local_setup_mocks(install_error = "No matching distribution found for jaxlib==0.5.0")
  err <- expect_error(suppressMessages(setup_numpyro_env(device = "cpu")), class = "rlang_error")
  msg <- conditionMessage(err)
  expect_match(msg, "3.12.4", fixed = TRUE)
  expect_match(msg, "Linux x86_64", fixed = TRUE)
  expect_match(conditionMessage(err$parent), "No matching distribution")
})

test_that("an environment that cannot be activated in this session asks for a restart", {
  skip_if_not_installed("reticulate", minimum_version = "1.31")
  local_setup_mocks(activate_error = "Python is already initialized")
  expect_warning(
    res <- suppressMessages(setup_numpyro_env(device = "cpu")),
    "Restart R"
  )
  expect_true(res)
})

test_that("an existing conda environment on an unsupported Python is reported", {
  skip_if_not_installed("reticulate", minimum_version = "1.31")
  calls <- local_setup_mocks(env_exists = TRUE, env_python_version = "3.9.18")
  expect_error(suppressMessages(setup_numpyro_env(method = "conda", device = "cpu")), "conda_remove")
  expect_null(calls$packages)
})

test_that("an existing conda environment on a supported Python is updated", {
  skip_if_not_installed("reticulate", minimum_version = "1.31")
  calls <- local_setup_mocks(env_exists = TRUE, env_python_version = "3.12.4")
  expect_true(suppressMessages(setup_numpyro_env(method = "conda", device = "cpu")))
  expect_null(calls$created)
  expect_true("jax==0.5.0" %in% calls$packages)
})

test_that("Metal pins jax-metal with the jax it was built for", {
  skip_if_not_installed("reticulate", minimum_version = "1.31")
  calls <- local_setup_mocks(platform = list(sysname = "Darwin", machine = "arm64", has_nvidia = FALSE))
  expect_true(suppressMessages(setup_numpyro_env(device = "metal")))
  expect_true(all(c("jax==0.4.34", "jaxlib==0.4.34", "jax-metal==0.1.1") %in% calls$packages))
})

test_that("an old reticulate is rejected before anything is installed", {
  skip_if_not_installed("reticulate")
  local_mocked_bindings(packageVersion = function(pkg, ...) package_version("1.30"), .package = "utils")
  expect_error(setup_numpyro_env(device = "cpu"), "1.31")
})

test_that(".python_version reads the version of a Python and NA otherwise", {
  expect_true(is.na(.python_version(file.path(tempdir(), "no-such-python"))))
  py <- Sys.which("python3")
  skip_if(!nzchar(py), "no python3 on the PATH")
  v <- .python_version(py)
  expect_s3_class(v, "numeric_version")
  expect_false(is.na(v))
})

test_that(".check_env_python rejects a Python of unknown version", {
  local_mocked_bindings(.python_version = function(python) numeric_version(NA_character_, strict = FALSE))
  expect_error(.check_env_python("env", "/x/python", "virtualenv"), "unknown version")
})

test_that(".numpyro_platform describes this machine", {
  p <- .numpyro_platform()
  expect_named(p, c("sysname", "machine", "has_nvidia"))
  expect_type(p$has_nvidia, "logical")
})
