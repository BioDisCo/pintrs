# Source inventory

All direct field writes are tracked by [Effects](Pintrs/Effects.lean).
Every Python body has a model of control flow and expression evaluation.
[PythonCalls](Pintrs/PythonCalls.lean) checks positional arguments against
Rust declarations. Outcome contracts restrict returned values and effects
of finite Python executions under the [documented assumptions](README.md).
The counts measure source selection. A body can have both kinds of proof.

| Source | Bodies | Typed extraction | Outcome contract | Neither |
|---|---:|---:|---:|---:|
| Rust | 311 | 311 | 0 | 0 |
| PyO3 methods (included in Rust) | 165 | 165 | 0 | 0 |
| Python | 499 | 92 | 408 | 0 |

## [python/pintrs/__init__.py](../python/pintrs/__init__.py)

| Definition | Typed extraction | Outcome contract | Control flow |
|---|---|---|---|
| `_dim_error_init` |  | [OutcomesConstruction](Pintrs/OutcomesConstruction.lean#L17) | [PythonControl](Pintrs/PythonControl.lean) |
| `_dim_error_str` |  | [OutcomesConstruction](Pintrs/OutcomesConstruction.lean#L23) | [PythonControl](Pintrs/PythonControl.lean) |
| `_QuantityMeta.__instancecheck__` |  | [OutcomesConstruction](Pintrs/OutcomesConstruction.lean#L29) | [PythonControl](Pintrs/PythonControl.lean) |
| `_QuantityMeta.__subclasscheck__` |  | [OutcomesConstruction](Pintrs/OutcomesConstruction.lean#L33) | [PythonControl](Pintrs/PythonControl.lean) |
| `_QuantityMeta.__getattr__` |  | [OutcomesConstruction](Pintrs/OutcomesConstruction.lean#L36) | [PythonControl](Pintrs/PythonControl.lean) |
| `Quantity.__new__` |  | [OutcomesConstruction](Pintrs/OutcomesConstruction.lean#L37) | [PythonControl](Pintrs/PythonControl.lean) |
| `Quantity.__init_subclass__` |  | [OutcomesConstruction](Pintrs/OutcomesConstruction.lean#L39) | [PythonControl](Pintrs/PythonControl.lean) |
| `Quantity.__class_getitem__` |  | [OutcomesConstruction](Pintrs/OutcomesConstruction.lean#L40) | [PythonControl](Pintrs/PythonControl.lean) |
| `_make_array_quantity` |  | [OutcomesConstruction](Pintrs/OutcomesConstruction.lean#L41) | [PythonControl](Pintrs/PythonControl.lean) |
| `set_application_registry` |  | [OutcomesConstruction](Pintrs/OutcomesConstruction.lean#L44) | [PythonControl](Pintrs/PythonControl.lean) |
| `get_application_registry` |  | [OutcomesConstruction](Pintrs/OutcomesConstruction.lean#L45) | [PythonControl](Pintrs/PythonControl.lean) |
| `_ureg_parse_expression_with_preprocessors` | [ParseAPI](Pintrs/ParseAPI.lean) |  | [PythonControl](Pintrs/PythonControl.lean) |
| `_ureg_parse_units_with_preprocessors` | [ParseAPI](Pintrs/ParseAPI.lean) |  | [PythonControl](Pintrs/PythonControl.lean) |
| `_ureg_call` | [Entrypoints](Pintrs/Entrypoints.lean) |  | [PythonControl](Pintrs/PythonControl.lean) |
| `wraps` |  | [OutcomesConstruction](Pintrs/OutcomesConstruction.lean#L48) | [PythonControl](Pintrs/PythonControl.lean) |
| `wraps.decorator` |  | [OutcomesConstruction](Pintrs/OutcomesConstruction.lean#L49) | [PythonControl](Pintrs/PythonControl.lean) |
| `wraps.decorator.wrapper` |  | [OutcomesConstruction](Pintrs/OutcomesConstruction.lean#L50) | [PythonControl](Pintrs/PythonControl.lean) |
| `check` |  | [OutcomesConstruction](Pintrs/OutcomesConstruction.lean#L57) | [PythonControl](Pintrs/PythonControl.lean) |
| `check.decorator` |  | [OutcomesConstruction](Pintrs/OutcomesConstruction.lean#L58) | [PythonControl](Pintrs/PythonControl.lean) |
| `check.decorator.wrapper` |  | [OutcomesConstruction](Pintrs/OutcomesConstruction.lean#L59) | [PythonControl](Pintrs/PythonControl.lean) |
| `GenericQuantity.__init__` |  | [OutcomesGeneric](Pintrs/OutcomesGeneric.lean#L22) | [PythonControl](Pintrs/PythonControl.lean) |
| `GenericQuantity.magnitude` |  | [OutcomesGeneric](Pintrs/OutcomesGeneric.lean#L25) | [PythonControl](Pintrs/PythonControl.lean) |
| `GenericQuantity.m` |  | [OutcomesGeneric](Pintrs/OutcomesGeneric.lean#L26) | [PythonControl](Pintrs/PythonControl.lean) |
| `GenericQuantity.units` |  | [OutcomesGeneric](Pintrs/OutcomesGeneric.lean#L27) | [PythonControl](Pintrs/PythonControl.lean) |
| `GenericQuantity.u` |  | [OutcomesGeneric](Pintrs/OutcomesGeneric.lean#L28) | [PythonControl](Pintrs/PythonControl.lean) |
| `GenericQuantity.dimensionality` |  | [OutcomesGeneric](Pintrs/OutcomesGeneric.lean#L29) | [PythonControl](Pintrs/PythonControl.lean) |
| `GenericQuantity.dimensionless` |  | [OutcomesGeneric](Pintrs/OutcomesGeneric.lean#L30) | [PythonControl](Pintrs/PythonControl.lean) |
| `GenericQuantity.to` | [GenericConversion](Pintrs/GenericConversion.lean) |  | [PythonControl](Pintrs/PythonControl.lean) |
| `GenericQuantity.to_base_units` | [GenericConversion](Pintrs/GenericConversion.lean) |  | [PythonControl](Pintrs/PythonControl.lean) |
| `GenericQuantity.to_root_units` |  | [OutcomesGeneric](Pintrs/OutcomesGeneric.lean#L31) | [PythonControl](Pintrs/PythonControl.lean) |
| `GenericQuantity.is_compatible_with` |  | [OutcomesGeneric](Pintrs/OutcomesGeneric.lean#L32) | [PythonControl](Pintrs/PythonControl.lean) |
| `GenericQuantity.__add__` |  | [OutcomesGeneric](Pintrs/OutcomesGeneric.lean#L34) | [PythonControl](Pintrs/PythonControl.lean) |
| `GenericQuantity.__radd__` |  | [OutcomesGeneric](Pintrs/OutcomesGeneric.lean#L35) | [PythonControl](Pintrs/PythonControl.lean) |
| `GenericQuantity.__sub__` |  | [OutcomesGeneric](Pintrs/OutcomesGeneric.lean#L36) | [PythonControl](Pintrs/PythonControl.lean) |
| `GenericQuantity.__rsub__` |  | [OutcomesGeneric](Pintrs/OutcomesGeneric.lean#L37) | [PythonControl](Pintrs/PythonControl.lean) |
| `GenericQuantity.__mul__` |  | [OutcomesGeneric](Pintrs/OutcomesGeneric.lean#L39) | [PythonControl](Pintrs/PythonControl.lean) |
| `GenericQuantity.__rmul__` |  | [OutcomesGeneric](Pintrs/OutcomesGeneric.lean#L40) | [PythonControl](Pintrs/PythonControl.lean) |
| `GenericQuantity.__truediv__` |  | [OutcomesGeneric](Pintrs/OutcomesGeneric.lean#L41) | [PythonControl](Pintrs/PythonControl.lean) |
| `GenericQuantity.__rtruediv__` |  | [OutcomesGeneric](Pintrs/OutcomesGeneric.lean#L42) | [PythonControl](Pintrs/PythonControl.lean) |
| `GenericQuantity.__pow__` |  | [OutcomesGeneric](Pintrs/OutcomesGeneric.lean#L44) | [PythonControl](Pintrs/PythonControl.lean) |
| `GenericQuantity.__neg__` |  | [OutcomesGeneric](Pintrs/OutcomesGeneric.lean#L46) | [PythonControl](Pintrs/PythonControl.lean) |
| `GenericQuantity.__abs__` |  | [OutcomesGeneric](Pintrs/OutcomesGeneric.lean#L47) | [PythonControl](Pintrs/PythonControl.lean) |
| `GenericQuantity._comparison_key` | [GenericKeys](Pintrs/GenericKeys.lean) |  | [PythonControl](Pintrs/PythonControl.lean) |
| `GenericQuantity.__eq__` | [GenericKeys](Pintrs/GenericKeys.lean) |  | [PythonControl](Pintrs/PythonControl.lean) |
| `GenericQuantity._compare` | [GenericKeys](Pintrs/GenericKeys.lean) |  | [PythonControl](Pintrs/PythonControl.lean) |
| `GenericQuantity.__lt__` | [GenericKeys](Pintrs/GenericKeys.lean) |  | [PythonControl](Pintrs/PythonControl.lean) |
| `GenericQuantity.__le__` | [GenericKeys](Pintrs/GenericKeys.lean) |  | [PythonControl](Pintrs/PythonControl.lean) |
| `GenericQuantity.__gt__` | [GenericKeys](Pintrs/GenericKeys.lean) |  | [PythonControl](Pintrs/PythonControl.lean) |
| `GenericQuantity.__ge__` | [GenericKeys](Pintrs/GenericKeys.lean) |  | [PythonControl](Pintrs/PythonControl.lean) |
| `GenericQuantity.__float__` |  | [OutcomesGeneric](Pintrs/OutcomesGeneric.lean#L48) | [PythonControl](Pintrs/PythonControl.lean) |
| `GenericQuantity.__int__` |  | [OutcomesGeneric](Pintrs/OutcomesGeneric.lean#L49) | [PythonControl](Pintrs/PythonControl.lean) |
| `GenericQuantity.__bool__` |  | [OutcomesGeneric](Pintrs/OutcomesGeneric.lean#L50) | [PythonControl](Pintrs/PythonControl.lean) |
| `GenericQuantity.__repr__` |  | [OutcomesGeneric](Pintrs/OutcomesGeneric.lean#L51) | [PythonControl](Pintrs/PythonControl.lean) |
| `GenericQuantity.__str__` |  | [OutcomesGeneric](Pintrs/OutcomesGeneric.lean#L53) | [PythonControl](Pintrs/PythonControl.lean) |
| `GenericQuantity.__format__` |  | [OutcomesGeneric](Pintrs/OutcomesGeneric.lean#L54) | [PythonControl](Pintrs/PythonControl.lean) |
| `GenericQuantity.__hash__` | [GenericKeys](Pintrs/GenericKeys.lean) |  | [PythonControl](Pintrs/PythonControl.lean) |
| `GenericQuantity.__reduce__` |  | [OutcomesGeneric](Pintrs/OutcomesGeneric.lean#L56) | [PythonControl](Pintrs/PythonControl.lean) |
| `GenericQuantity.check` |  | [OutcomesGeneric](Pintrs/OutcomesGeneric.lean#L57) | [PythonControl](Pintrs/PythonControl.lean) |
| `Measurement.__init__` | [Uncertainty](Pintrs/Uncertainty.lean) |  | [PythonControl](Pintrs/PythonControl.lean) |
| `Measurement.value` |  | [OutcomesMeasurement](Pintrs/OutcomesMeasurement.lean#L16) | [PythonControl](Pintrs/PythonControl.lean) |
| `Measurement.error` |  | [OutcomesMeasurement](Pintrs/OutcomesMeasurement.lean#L17) | [PythonControl](Pintrs/PythonControl.lean) |
| `Measurement.magnitude` |  | [OutcomesMeasurement](Pintrs/OutcomesMeasurement.lean#L18) | [PythonControl](Pintrs/PythonControl.lean) |
| `Measurement.units` |  | [OutcomesMeasurement](Pintrs/OutcomesMeasurement.lean#L19) | [PythonControl](Pintrs/PythonControl.lean) |
| `Measurement.rel` |  | [OutcomesMeasurement](Pintrs/OutcomesMeasurement.lean#L20) | [PythonControl](Pintrs/PythonControl.lean) |
| `Measurement.__repr__` |  | [OutcomesMeasurement](Pintrs/OutcomesMeasurement.lean#L22) | [PythonControl](Pintrs/PythonControl.lean) |
| `Measurement.__str__` |  | [OutcomesMeasurement](Pintrs/OutcomesMeasurement.lean#L25) | [PythonControl](Pintrs/PythonControl.lean) |
| `Measurement.__add__` | [Uncertainty](Pintrs/Uncertainty.lean) |  | [PythonControl](Pintrs/PythonControl.lean) |
| `Measurement.__radd__` |  | [OutcomesMeasurement](Pintrs/OutcomesMeasurement.lean#L26) | [PythonControl](Pintrs/PythonControl.lean) |
| `Measurement.__sub__` | [Uncertainty](Pintrs/Uncertainty.lean) |  | [PythonControl](Pintrs/PythonControl.lean) |
| `Measurement.__rsub__` |  | [OutcomesMeasurement](Pintrs/OutcomesMeasurement.lean#L27) | [PythonControl](Pintrs/PythonControl.lean) |
| `Measurement._convert_error` | [Uncertainty](Pintrs/Uncertainty.lean) |  | [PythonControl](Pintrs/PythonControl.lean) |
| `Measurement.to` | [Uncertainty](Pintrs/Uncertainty.lean) |  | [PythonControl](Pintrs/PythonControl.lean) |
| `Measurement.to_base_units` |  | [OutcomesMeasurement](Pintrs/OutcomesMeasurement.lean#L30) | [PythonControl](Pintrs/PythonControl.lean) |
| `Measurement.to_root_units` |  | [OutcomesMeasurement](Pintrs/OutcomesMeasurement.lean#L31) | [PythonControl](Pintrs/PythonControl.lean) |
| `Measurement.__mul__` | [Uncertainty](Pintrs/Uncertainty.lean) |  | [PythonControl](Pintrs/PythonControl.lean) |
| `Measurement.__rmul__` |  | [OutcomesMeasurement](Pintrs/OutcomesMeasurement.lean#L32) | [PythonControl](Pintrs/PythonControl.lean) |
| `Measurement.__truediv__` | [Uncertainty](Pintrs/Uncertainty.lean) |  | [PythonControl](Pintrs/PythonControl.lean) |
| `Measurement.__rtruediv__` |  | [OutcomesMeasurement](Pintrs/OutcomesMeasurement.lean#L33) | [PythonControl](Pintrs/PythonControl.lean) |
| `_register_delta_units` |  | [OutcomesConstruction](Pintrs/OutcomesConstruction.lean#L63) | [PythonControl](Pintrs/PythonControl.lean) |
| `_is_array_like` |  | [OutcomesConstruction](Pintrs/OutcomesConstruction.lean#L64) | [PythonControl](Pintrs/PythonControl.lean) |
| `make_quantity` |  | [OutcomesConstruction](Pintrs/OutcomesConstruction.lean#L67) | [PythonControl](Pintrs/PythonControl.lean) |
| `_denominator_parts` | [Denominators](Pintrs/Denominators.lean) |  | [PythonControl](Pintrs/PythonControl.lean) |
| `_Dimensionality.__init__` |  | [OutcomesConstruction](Pintrs/OutcomesConstruction.lean#L69) | [PythonControl](Pintrs/PythonControl.lean) |
| `_Dimensionality.__str__` |  | [OutcomesConstruction](Pintrs/OutcomesConstruction.lean#L74) | [PythonControl](Pintrs/PythonControl.lean) |
| `_Dimensionality.__repr__` |  | [OutcomesConstruction](Pintrs/OutcomesConstruction.lean#L75) | [PythonControl](Pintrs/PythonControl.lean) |
| `_Dimensionality.__hash__` |  | [OutcomesConstruction](Pintrs/OutcomesConstruction.lean#L76) | [PythonControl](Pintrs/PythonControl.lean) |
| `_Dimensionality.__eq__` |  | [OutcomesConstruction](Pintrs/OutcomesConstruction.lean#L77) | [PythonControl](Pintrs/PythonControl.lean) |
| `_Dimensionality.__contains__` |  | [OutcomesConstruction](Pintrs/OutcomesConstruction.lean#L79) | [PythonControl](Pintrs/PythonControl.lean) |
| `_Dimensionality.__bool__` |  | [OutcomesConstruction](Pintrs/OutcomesConstruction.lean#L81) | [PythonControl](Pintrs/PythonControl.lean) |
| `_parse_dimensionality` |  | [OutcomesConstruction](Pintrs/OutcomesConstruction.lean#L82) | [PythonControl](Pintrs/PythonControl.lean) |
| `_make_dimensionality_property` |  | [OutcomesConstruction](Pintrs/OutcomesConstruction.lean#L83) | [PythonControl](Pintrs/PythonControl.lean) |
| `_make_dimensionality_property._getter` |  | [OutcomesConstruction](Pintrs/OutcomesConstruction.lean#L84) | [PythonControl](Pintrs/PythonControl.lean) |
| `_raq_array_ufunc` |  | [OutcomesRouting](Pintrs/OutcomesRouting.lean#L24) | [PythonControl](Pintrs/PythonControl.lean) |
| `_raq_to_py` |  | [OutcomesRouting](Pintrs/OutcomesRouting.lean#L30) | [PythonControl](Pintrs/PythonControl.lean) |
| `_make_raq_binop` |  | [OutcomesRouting](Pintrs/OutcomesRouting.lean#L32) | [PythonControl](Pintrs/PythonControl.lean) |
| `_make_raq_binop._binop` | [NativeOps](Pintrs/NativeOps.lean) |  | [PythonControl](Pintrs/PythonControl.lean) |
| `_make_raq_additive` |  | [OutcomesRouting](Pintrs/OutcomesRouting.lean#L33) | [PythonControl](Pintrs/PythonControl.lean) |
| `_make_raq_additive._binop` | [NativeOps](Pintrs/NativeOps.lean) |  | [PythonControl](Pintrs/PythonControl.lean) |
| `_make_raq_binop_fast` |  | [OutcomesRouting](Pintrs/OutcomesRouting.lean#L34) | [PythonControl](Pintrs/PythonControl.lean) |
| `_make_raq_binop_fast._binop` | [Operators](Pintrs/Operators.lean) |  | [PythonControl](Pintrs/PythonControl.lean) |
| `_make_raq_method` |  | [OutcomesRouting](Pintrs/OutcomesRouting.lean#L35) | [PythonControl](Pintrs/PythonControl.lean) |
| `_make_raq_method._method` |  | [OutcomesRouting](Pintrs/OutcomesRouting.lean#L36) | [PythonControl](Pintrs/PythonControl.lean) |
| `_raq_array_function` |  | [OutcomesRouting](Pintrs/OutcomesRouting.lean#L38) | [PythonControl](Pintrs/PythonControl.lean) |
| `_rq_array_ufunc` |  | [OutcomesRouting](Pintrs/OutcomesRouting.lean#L39) | [PythonControl](Pintrs/PythonControl.lean) |
| `_q_REGISTRY` |  | [OutcomesRouting](Pintrs/OutcomesRouting.lean#L43) | [PythonControl](Pintrs/PythonControl.lean) |
| `_u_REGISTRY` |  | [OutcomesRouting](Pintrs/OutcomesRouting.lean#L44) | [PythonControl](Pintrs/PythonControl.lean) |
| `_unit_array_mul` |  | [OutcomesRouting](Pintrs/OutcomesRouting.lean#L45) | [PythonControl](Pintrs/PythonControl.lean) |
| `_unit_array_rmul` |  | [OutcomesRouting](Pintrs/OutcomesRouting.lean#L47) | [PythonControl](Pintrs/PythonControl.lean) |
| `_unit_array_truediv` |  | [OutcomesRouting](Pintrs/OutcomesRouting.lean#L49) | [PythonControl](Pintrs/PythonControl.lean) |
| `_unit_array_rtruediv` |  | [OutcomesRouting](Pintrs/OutcomesRouting.lean#L51) | [PythonControl](Pintrs/PythonControl.lean) |
| `_ureg_get_dimensionality_compat` |  | [OutcomesRegistry](Pintrs/OutcomesRegistry.lean#L18) | [PythonControl](Pintrs/PythonControl.lean) |
| `_ureg_wraps` |  | [OutcomesRegistry](Pintrs/OutcomesRegistry.lean#L20) | [PythonControl](Pintrs/PythonControl.lean) |
| `_ureg_check` |  | [OutcomesRegistry](Pintrs/OutcomesRegistry.lean#L21) | [PythonControl](Pintrs/PythonControl.lean) |
| `_ureg_measurement` |  | [OutcomesRegistry](Pintrs/OutcomesRegistry.lean#L22) | [PythonControl](Pintrs/PythonControl.lean) |
| `_ureg_setup_matplotlib` |  | [OutcomesRegistry](Pintrs/OutcomesRegistry.lean#L24) | [PythonControl](Pintrs/PythonControl.lean) |
| `_ensure_registry_initialized` |  | [OutcomesRegistry](Pintrs/OutcomesRegistry.lean#L25) | [PythonControl](Pintrs/PythonControl.lean) |
| `_get_active_contexts` | [Settings](Pintrs/Settings.lean) |  | [PythonControl](Pintrs/PythonControl.lean) |
| `_ureg_context` |  | [OutcomesRegistry](Pintrs/OutcomesRegistry.lean#L27) | [PythonControl](Pintrs/PythonControl.lean), [ContextSafety](Pintrs/ContextSafety.lean) |
| `_ureg_add_context` |  | [OutcomesRegistry](Pintrs/OutcomesRegistry.lean#L30) | [PythonControl](Pintrs/PythonControl.lean) |
| `_ureg_remove_context` |  | [OutcomesRegistry](Pintrs/OutcomesRegistry.lean#L32) | [PythonControl](Pintrs/PythonControl.lean) |
| `_ureg_enable_contexts` |  | [OutcomesRegistry](Pintrs/OutcomesRegistry.lean#L33) | [PythonControl](Pintrs/PythonControl.lean), [ContextSafety](Pintrs/ContextSafety.lean), [Prerequisites](Pintrs/Prerequisites.lean) |
| `_ureg_disable_contexts` |  | [OutcomesRegistry](Pintrs/OutcomesRegistry.lean#L34) | [PythonControl](Pintrs/PythonControl.lean) |
| `_ureg_with_context` |  | [OutcomesRegistry](Pintrs/OutcomesRegistry.lean#L36) | [PythonControl](Pintrs/PythonControl.lean) |
| `_ureg_get_group` |  | [OutcomesRegistry](Pintrs/OutcomesRegistry.lean#L37) | [PythonControl](Pintrs/PythonControl.lean) |
| `_ureg_get_system` |  | [OutcomesRegistry](Pintrs/OutcomesRegistry.lean#L39) | [PythonControl](Pintrs/PythonControl.lean) |
| `_ureg_parse_units_as_container` |  | [OutcomesRegistry](Pintrs/OutcomesRegistry.lean#L41) | [PythonControl](Pintrs/PythonControl.lean) |
| `_ureg_parse_pattern` |  | [OutcomesRegistry](Pintrs/OutcomesRegistry.lean#L43) | [PythonControl](Pintrs/PythonControl.lean) |
| `_ureg_pi_theorem` |  | [OutcomesRegistry](Pintrs/OutcomesRegistry.lean#L44) | [PythonControl](Pintrs/PythonControl.lean) |
| `_null_space` |  | [OutcomesRegistry](Pintrs/OutcomesRegistry.lean#L52) | [PythonControl](Pintrs/PythonControl.lean) |
| `_get_context_registry` |  | [OutcomesRegistry](Pintrs/OutcomesRegistry.lean#L63) | [PythonControl](Pintrs/PythonControl.lean) |
| `_quantity_to_with_context` | [Bridge](Pintrs/Bridge.lean) |  | [PythonControl](Pintrs/PythonControl.lean) |
| `_initial_config` | [Settings](Pintrs/Settings.lean) |  | [PythonControl](Pintrs/PythonControl.lean) |
| `_get_config` | [Settings](Pintrs/Settings.lean) |  | [PythonControl](Pintrs/PythonControl.lean) |
| `_make_config_property` |  | [OutcomesRegistry](Pintrs/OutcomesRegistry.lean#L64) | [PythonControl](Pintrs/PythonControl.lean) |
| `_make_config_property.getter` |  | [OutcomesRegistry](Pintrs/OutcomesRegistry.lean#L65) | [PythonControl](Pintrs/PythonControl.lean) |
| `_make_config_property.setter` |  | [OutcomesRegistry](Pintrs/OutcomesRegistry.lean#L66) | [PythonControl](Pintrs/PythonControl.lean) |
| `_ureg_set_fmt_locale` |  | [OutcomesRegistry](Pintrs/OutcomesRegistry.lean#L67) | [PythonControl](Pintrs/PythonControl.lean) |
| `_is_duck_array` |  | [OutcomesRegistry](Pintrs/OutcomesRegistry.lean#L68) | [PythonControl](Pintrs/PythonControl.lean) |
| `_ureg_quantity` | [Factory](Pintrs/Factory.lean) |  | [PythonControl](Pintrs/PythonControl.lean) |
| `_SystemLister.__init__` |  | [OutcomesRegistry](Pintrs/OutcomesRegistry.lean#L71) | [PythonControl](Pintrs/PythonControl.lean) |
| `_SystemLister.__dir__` |  | [OutcomesRegistry](Pintrs/OutcomesRegistry.lean#L72) | [PythonControl](Pintrs/PythonControl.lean) |
| `_SystemLister.__getattr__` |  | [OutcomesRegistry](Pintrs/OutcomesRegistry.lean#L73) | [PythonControl](Pintrs/PythonControl.lean) |
| `_SystemLister.__repr__` |  | [OutcomesRegistry](Pintrs/OutcomesRegistry.lean#L74) | [PythonControl](Pintrs/PythonControl.lean) |
| `_ureg_sys_getter` |  | [OutcomesRegistry](Pintrs/OutcomesRegistry.lean#L75) | [PythonControl](Pintrs/PythonControl.lean) |
| `_Formatter.__init__` |  | [OutcomesRegistry](Pintrs/OutcomesRegistry.lean#L76) | [PythonControl](Pintrs/PythonControl.lean) |
| `_ureg_formatter_getter` |  | [OutcomesRegistry](Pintrs/OutcomesRegistry.lean#L77) | [PythonControl](Pintrs/PythonControl.lean) |
| `_q_ndim` |  | [OutcomesScalarMethods](Pintrs/OutcomesScalarMethods.lean#L15) | [PythonControl](Pintrs/PythonControl.lean) |
| `_q_shape` |  | [OutcomesScalarMethods](Pintrs/OutcomesScalarMethods.lean#L16) | [PythonControl](Pintrs/PythonControl.lean) |
| `_q_dtype` |  | [OutcomesScalarMethods](Pintrs/OutcomesScalarMethods.lean#L17) | [PythonControl](Pintrs/PythonControl.lean) |
| `_q_real` |  | [OutcomesScalarMethods](Pintrs/OutcomesScalarMethods.lean#L18) | [PythonControl](Pintrs/PythonControl.lean) |
| `_q_imag` |  | [OutcomesScalarMethods](Pintrs/OutcomesScalarMethods.lean#L19) | [PythonControl](Pintrs/PythonControl.lean) |
| `_q_transpose` |  | [OutcomesScalarMethods](Pintrs/OutcomesScalarMethods.lean#L20) | [PythonControl](Pintrs/PythonControl.lean) |
| `_q_clip` |  | [OutcomesScalarMethods](Pintrs/OutcomesScalarMethods.lean#L21) | [PythonControl](Pintrs/PythonControl.lean) |
| `_q_dot` |  | [OutcomesScalarMethods](Pintrs/OutcomesScalarMethods.lean#L27) | [PythonControl](Pintrs/PythonControl.lean) |
| `_q_prod` |  | [OutcomesScalarMethods](Pintrs/OutcomesScalarMethods.lean#L30) | [PythonControl](Pintrs/PythonControl.lean) |
| `_q_fill` |  | [OutcomesScalarMethods](Pintrs/OutcomesScalarMethods.lean#L31) | [PythonControl](Pintrs/PythonControl.lean) |
| `_q_flat` |  | [OutcomesScalarMethods](Pintrs/OutcomesScalarMethods.lean#L32) | [PythonControl](Pintrs/PythonControl.lean) |
| `_q_put` |  | [OutcomesScalarMethods](Pintrs/OutcomesScalarMethods.lean#L34) | [PythonControl](Pintrs/PythonControl.lean) |
| `_q_searchsorted` |  | [OutcomesScalarMethods](Pintrs/OutcomesScalarMethods.lean#L36) | [PythonControl](Pintrs/PythonControl.lean) |
| `_q_tolist` |  | [OutcomesScalarMethods](Pintrs/OutcomesScalarMethods.lean#L38) | [PythonControl](Pintrs/PythonControl.lean) |
| `_q_from_list` |  | [OutcomesScalarMethods](Pintrs/OutcomesScalarMethods.lean#L39) | [PythonControl](Pintrs/PythonControl.lean) |
| `_q_from_sequence` |  | [OutcomesScalarMethods](Pintrs/OutcomesScalarMethods.lean#L43) | [PythonControl](Pintrs/PythonControl.lean) |
| `_q_compute` |  | [OutcomesScalarMethods](Pintrs/OutcomesScalarMethods.lean#L44) | [PythonControl](Pintrs/PythonControl.lean) |
| `_q_persist` |  | [OutcomesScalarMethods](Pintrs/OutcomesScalarMethods.lean#L45) | [PythonControl](Pintrs/PythonControl.lean) |
| `_q_visualize` |  | [OutcomesScalarMethods](Pintrs/OutcomesScalarMethods.lean#L46) | [PythonControl](Pintrs/PythonControl.lean) |
| `_ureg_define` | [DefinitionAPI](Pintrs/DefinitionAPI.lean) |  | [PythonControl](Pintrs/PythonControl.lean) |
| `_ureg_define_alias` |  | [OutcomesRegistry](Pintrs/OutcomesRegistry.lean#L79) | [PythonControl](Pintrs/PythonControl.lean) |
| `_quantity_format_babel` |  | [OutcomesScalarMethods](Pintrs/OutcomesScalarMethods.lean#L47) | [PythonControl](Pintrs/PythonControl.lean) |
| `_unit_format_babel` |  | [OutcomesScalarMethods](Pintrs/OutcomesScalarMethods.lean#L50) | [PythonControl](Pintrs/PythonControl.lean) |
| `_quantity_format` | [Entrypoints](Pintrs/Entrypoints.lean) |  | [PythonControl](Pintrs/PythonControl.lean) |
| `_unit_format` | [Entrypoints](Pintrs/Entrypoints.lean) |  | [PythonControl](Pintrs/PythonControl.lean) |
| `_unit_systems` |  | [OutcomesRegistry](Pintrs/OutcomesRegistry.lean#L84) | [PythonControl](Pintrs/PythonControl.lean) |
| `_to_arr` |  | [OutcomesRouting](Pintrs/OutcomesRouting.lean#L55) | [PythonControl](Pintrs/PythonControl.lean) |
| `_is_array_quantity` |  | [OutcomesRouting](Pintrs/OutcomesRouting.lean#L56) | [PythonControl](Pintrs/PythonControl.lean) |
| `_ensure_multiplicative` |  | [OutcomesRouting](Pintrs/OutcomesRouting.lean#L59) | [PythonControl](Pintrs/PythonControl.lean) |
| `_guard_reflected_operand` |  | [OutcomesRouting](Pintrs/OutcomesRouting.lean#L61) | [PythonControl](Pintrs/PythonControl.lean) |
| `_is_nan` |  | [OutcomesRouting](Pintrs/OutcomesRouting.lean#L64) | [PythonControl](Pintrs/PythonControl.lean) |
| `_q_host_array` |  | [OutcomesRouting](Pintrs/OutcomesRouting.lean#L65) | [PythonControl](Pintrs/PythonControl.lean) |
| `_make_q_array_router` |  | [OutcomesRouting](Pintrs/OutcomesRouting.lean#L66) | [PythonControl](Pintrs/PythonControl.lean) |
| `_make_q_array_router._op` | [Operators](Pintrs/Operators.lean) |  | [PythonControl](Pintrs/PythonControl.lean) |
| `_q_nan_aware_scalar` |  | [OutcomesRouting](Pintrs/OutcomesRouting.lean#L67) | [PythonControl](Pintrs/PythonControl.lean) |
| `_q_nan_aware_scalar._scalar` |  | [OutcomesRouting](Pintrs/OutcomesRouting.lean#L68) | [PythonControl](Pintrs/PythonControl.lean) |
| `_q_arr_mul_body` |  | [OutcomesRouting](Pintrs/OutcomesRouting.lean#L70) | [PythonControl](Pintrs/PythonControl.lean) |
| `_q_arr_rmul_body` |  | [OutcomesRouting](Pintrs/OutcomesRouting.lean#L71) | [PythonControl](Pintrs/PythonControl.lean) |
| `_q_arr_truediv_body` |  | [OutcomesRouting](Pintrs/OutcomesRouting.lean#L72) | [PythonControl](Pintrs/PythonControl.lean) |
| `_q_arr_rtruediv_body` |  | [OutcomesRouting](Pintrs/OutcomesRouting.lean#L73) | [PythonControl](Pintrs/PythonControl.lean) |
| `_q_arr_host` |  | [OutcomesRouting](Pintrs/OutcomesRouting.lean#L76) | [PythonControl](Pintrs/PythonControl.lean) |
| `_q_arr_host._body` |  | [OutcomesRouting](Pintrs/OutcomesRouting.lean#L77) | [PythonControl](Pintrs/PythonControl.lean) |
| `_make_q_array_op` |  | [OutcomesRouting](Pintrs/OutcomesRouting.lean#L78) | [PythonControl](Pintrs/PythonControl.lean) |
| `_make_q_array_op._op` |  | [OutcomesRouting](Pintrs/OutcomesRouting.lean#L79) | [PythonControl](Pintrs/PythonControl.lean) |

## [python/pintrs/context.py](../python/pintrs/context.py)

| Definition | Typed extraction | Outcome contract | Control flow |
|---|---|---|---|
| `Context.__init__` |  | [OutcomesContexts](Pintrs/OutcomesContexts.lean#L14) | [PythonControl](Pintrs/PythonControl.lean) |
| `Context.transforms` |  | [OutcomesContexts](Pintrs/OutcomesContexts.lean#L18) | [PythonControl](Pintrs/PythonControl.lean) |
| `Context.defaults` |  | [OutcomesContexts](Pintrs/OutcomesContexts.lean#L19) | [PythonControl](Pintrs/PythonControl.lean) |
| `Context.add_transformation` |  | [OutcomesContexts](Pintrs/OutcomesContexts.lean#L20) | [PythonControl](Pintrs/PythonControl.lean) |
| `Context.transform` |  | [OutcomesContexts](Pintrs/OutcomesContexts.lean#L22) | [PythonControl](Pintrs/PythonControl.lean) |
| `Context.from_lines` |  | [OutcomesContexts](Pintrs/OutcomesContexts.lean#L26) | [PythonControl](Pintrs/PythonControl.lean) |
| `Context.get` |  | [OutcomesContexts](Pintrs/OutcomesContexts.lean#L28) | [PythonControl](Pintrs/PythonControl.lean) |
| `_build_spectroscopy_context` |  | [OutcomesContexts](Pintrs/OutcomesContexts.lean#L29) | [PythonControl](Pintrs/PythonControl.lean) |
| `_build_spectroscopy_context._len_to_freq` | [Contexts](Pintrs/Contexts.lean) |  | [PythonControl](Pintrs/PythonControl.lean) |
| `_build_spectroscopy_context._freq_to_len` | [Contexts](Pintrs/Contexts.lean) |  | [PythonControl](Pintrs/PythonControl.lean) |
| `_build_spectroscopy_context._len_to_energy` | [Contexts](Pintrs/Contexts.lean) |  | [PythonControl](Pintrs/PythonControl.lean) |
| `_build_spectroscopy_context._energy_to_len` | [Contexts](Pintrs/Contexts.lean) |  | [PythonControl](Pintrs/PythonControl.lean) |
| `_build_spectroscopy_context._freq_to_energy` | [Contexts](Pintrs/Contexts.lean) |  | [PythonControl](Pintrs/PythonControl.lean) |
| `_build_spectroscopy_context._energy_to_freq` | [Contexts](Pintrs/Contexts.lean) |  | [PythonControl](Pintrs/PythonControl.lean) |
| `_build_boltzmann_context` |  | [OutcomesContexts](Pintrs/OutcomesContexts.lean#L37) | [PythonControl](Pintrs/PythonControl.lean) |
| `_build_boltzmann_context._energy_to_temp` | [Contexts](Pintrs/Contexts.lean) |  | [PythonControl](Pintrs/PythonControl.lean) |
| `_build_boltzmann_context._temp_to_energy` | [Contexts](Pintrs/Contexts.lean) |  | [PythonControl](Pintrs/PythonControl.lean) |
| `_build_chemistry_context` |  | [OutcomesContexts](Pintrs/OutcomesContexts.lean#L41) | [PythonControl](Pintrs/PythonControl.lean) |
| `_build_chemistry_context._amount_to_count` | [Contexts](Pintrs/Contexts.lean) |  | [PythonControl](Pintrs/PythonControl.lean) |
| `_build_chemistry_context._count_to_amount` | [Contexts](Pintrs/Contexts.lean) |  | [PythonControl](Pintrs/PythonControl.lean) |
| `ActiveContexts.__init__` |  | [OutcomesContexts](Pintrs/OutcomesContexts.lean#L45) | [PythonControl](Pintrs/PythonControl.lean) |
| `ActiveContexts.active` |  | [OutcomesContexts](Pintrs/OutcomesContexts.lean#L46) | [PythonControl](Pintrs/PythonControl.lean) |
| `ActiveContexts.enable` | [ContextSafety](Pintrs/ContextSafety.lean) |  | [PythonControl](Pintrs/PythonControl.lean), [Prerequisites](Pintrs/Prerequisites.lean) |
| `ActiveContexts.disable` |  | [OutcomesContexts](Pintrs/OutcomesContexts.lean#L47) | [PythonControl](Pintrs/PythonControl.lean) |
| `ActiveContexts.clear` |  | [OutcomesContexts](Pintrs/OutcomesContexts.lean#L50) | [PythonControl](Pintrs/PythonControl.lean) |
| `ActiveContexts.__call__` |  | [OutcomesContexts](Pintrs/OutcomesContexts.lean#L51) | [PythonControl](Pintrs/PythonControl.lean), [ContextSafety](Pintrs/ContextSafety.lean) |
| `ActiveContexts.find_transform` | [Contexts](Pintrs/Contexts.lean) |  | [PythonControl](Pintrs/PythonControl.lean) |

## [python/pintrs/definitions.py](../python/pintrs/definitions.py)

| Definition | Typed extraction | Outcome contract | Control flow |
|---|---|---|---|
| `_extract_unit_name` |  | [OutcomesContexts](Pintrs/OutcomesContexts.lean#L59) | [PythonControl](Pintrs/PythonControl.lean) |
| `_parse_definition_blocks` |  | [OutcomesContexts](Pintrs/OutcomesContexts.lean#L63) | [PythonControl](Pintrs/PythonControl.lean) |
| `_load_definitions` |  | [OutcomesContexts](Pintrs/OutcomesContexts.lean#L68) | [PythonControl](Pintrs/PythonControl.lean) |
| `_use_embedded_definitions` |  | [OutcomesContexts](Pintrs/OutcomesContexts.lean#L72) | [PythonControl](Pintrs/PythonControl.lean) |
| `build_groups_from_definitions` |  | [OutcomesContexts](Pintrs/OutcomesContexts.lean#L73) | [PythonControl](Pintrs/PythonControl.lean) |
| `build_systems_from_definitions` |  | [OutcomesContexts](Pintrs/OutcomesContexts.lean#L76) | [PythonControl](Pintrs/PythonControl.lean) |

## [python/pintrs/formatting.py](../python/pintrs/formatting.py)

| Definition | Typed extraction | Outcome contract | Control flow |
|---|---|---|---|
| `_format_default_magnitude` |  | [OutcomesFormatting](Pintrs/OutcomesFormatting.lean#L16) | [PythonControl](Pintrs/PythonControl.lean) |
| `_parse_format_spec` |  | [OutcomesFormatting](Pintrs/OutcomesFormatting.lean#L17) | [PythonControl](Pintrs/PythonControl.lean) |
| `_get_components` |  | [OutcomesFormatting](Pintrs/OutcomesFormatting.lean#L23) | [PythonControl](Pintrs/PythonControl.lean) |
| `_parse_unit_str_to_components` |  | [OutcomesFormatting](Pintrs/OutcomesFormatting.lean#L25) | [PythonControl](Pintrs/PythonControl.lean) |
| `_parse_unit_token` |  | [OutcomesFormatting](Pintrs/OutcomesFormatting.lean#L29) | [PythonControl](Pintrs/PythonControl.lean) |
| `_format_components` |  | [OutcomesFormatting](Pintrs/OutcomesFormatting.lean#L32) | [PythonControl](Pintrs/PythonControl.lean) |
| `_format_components._fmt` |  | [OutcomesFormatting](Pintrs/OutcomesFormatting.lean#L40) | [PythonControl](Pintrs/PythonControl.lean) |
| `_split_si_prefix` |  | [OutcomesFormatting](Pintrs/OutcomesFormatting.lean#L47) | [PythonControl](Pintrs/PythonControl.lean) |
| `_format_siunitx` |  | [OutcomesFormatting](Pintrs/OutcomesFormatting.lean#L50) | [PythonControl](Pintrs/PythonControl.lean) |
| `format_unit` |  | [OutcomesFormatting](Pintrs/OutcomesFormatting.lean#L55) | [PythonControl](Pintrs/PythonControl.lean) |
| `format_quantity` |  | [OutcomesFormatting](Pintrs/OutcomesFormatting.lean#L59) | [PythonControl](Pintrs/PythonControl.lean) |

## [python/pintrs/group.py](../python/pintrs/group.py)

| Definition | Typed extraction | Outcome contract | Control flow |
|---|---|---|---|
| `Group.__init__` |  | [OutcomesGroups](Pintrs/OutcomesGroups.lean#L20) | [PythonControl](Pintrs/PythonControl.lean) |
| `Group.add_units` |  | [OutcomesGroups](Pintrs/OutcomesGroups.lean#L22) | [PythonControl](Pintrs/PythonControl.lean) |
| `Group.remove_units` |  | [OutcomesGroups](Pintrs/OutcomesGroups.lean#L23) | [PythonControl](Pintrs/PythonControl.lean) |
| `Group.add_used_groups` |  | [OutcomesGroups](Pintrs/OutcomesGroups.lean#L24) | [PythonControl](Pintrs/PythonControl.lean) |
| `Group._would_create_cycle` |  | [OutcomesGroups](Pintrs/OutcomesGroups.lean#L27) | [PythonControl](Pintrs/PythonControl.lean) |
| `Group._has_path_to` |  | [OutcomesGroups](Pintrs/OutcomesGroups.lean#L30) | [PythonControl](Pintrs/PythonControl.lean) |
| `Group.remove_used_groups` |  | [OutcomesGroups](Pintrs/OutcomesGroups.lean#L36) | [PythonControl](Pintrs/PythonControl.lean) |
| `Group.members` |  | [OutcomesGroups](Pintrs/OutcomesGroups.lean#L38) | [PythonControl](Pintrs/PythonControl.lean) |
| `Group.__contains__` |  | [OutcomesGroups](Pintrs/OutcomesGroups.lean#L42) | [PythonControl](Pintrs/PythonControl.lean) |
| `Group.__iter__` |  | [OutcomesGroups](Pintrs/OutcomesGroups.lean#L43) | [PythonControl](Pintrs/PythonControl.lean) |
| `Group.__len__` |  | [OutcomesGroups](Pintrs/OutcomesGroups.lean#L44) | [PythonControl](Pintrs/PythonControl.lean) |
| `Group.__repr__` |  | [OutcomesGroups](Pintrs/OutcomesGroups.lean#L45) | [PythonControl](Pintrs/PythonControl.lean) |
| `Group.get` |  | [OutcomesGroups](Pintrs/OutcomesGroups.lean#L46) | [PythonControl](Pintrs/PythonControl.lean) |
| `Group.from_lines` |  | [OutcomesGroups](Pintrs/OutcomesGroups.lean#L47) | [PythonControl](Pintrs/PythonControl.lean) |
| `_ensure_root_group` |  | [OutcomesGroups](Pintrs/OutcomesGroups.lean#L49) | [PythonControl](Pintrs/PythonControl.lean) |
| `_build_builtin_groups` |  | [OutcomesGroups](Pintrs/OutcomesGroups.lean#L52) | [PythonControl](Pintrs/PythonControl.lean) |

## [python/pintrs/logarithmic.py](../python/pintrs/logarithmic.py)

| Definition | Typed extraction | Outcome contract | Control flow |
|---|---|---|---|
| `LogarithmicQuantity._canonical_units` | [Levels](Pintrs/Levels.lean) |  | [PythonControl](Pintrs/PythonControl.lean) |
| `LogarithmicQuantity.__init__` |  | [OutcomesLevels](Pintrs/OutcomesLevels.lean#L18) | [PythonControl](Pintrs/PythonControl.lean) |
| `LogarithmicQuantity.magnitude` | [Levels](Pintrs/Levels.lean) |  | [PythonControl](Pintrs/PythonControl.lean) |
| `LogarithmicQuantity.m` | [Levels](Pintrs/Levels.lean) |  | [PythonControl](Pintrs/PythonControl.lean) |
| `LogarithmicQuantity.units` | [Levels](Pintrs/Levels.lean) |  | [PythonControl](Pintrs/PythonControl.lean) |
| `LogarithmicQuantity.to_linear` | [Levels](Pintrs/Levels.lean) |  | [PythonControl](Pintrs/PythonControl.lean) |
| `LogarithmicQuantity.from_linear` | [Levels](Pintrs/Levels.lean) |  | [PythonControl](Pintrs/PythonControl.lean) |
| `LogarithmicQuantity.to` |  | [OutcomesLevels](Pintrs/OutcomesLevels.lean#L21) | [PythonControl](Pintrs/PythonControl.lean) |
| `LogarithmicQuantity.to_quantity` |  | [OutcomesLevels](Pintrs/OutcomesLevels.lean#L33) | [PythonControl](Pintrs/PythonControl.lean) |
| `LogarithmicQuantity.__repr__` |  | [OutcomesLevels](Pintrs/OutcomesLevels.lean#L37) | [PythonControl](Pintrs/PythonControl.lean) |
| `LogarithmicQuantity.__str__` |  | [OutcomesLevels](Pintrs/OutcomesLevels.lean#L39) | [PythonControl](Pintrs/PythonControl.lean) |
| `LogarithmicQuantity.__add__` |  | [OutcomesLevels](Pintrs/OutcomesLevels.lean#L40) | [PythonControl](Pintrs/PythonControl.lean) |
| `LogarithmicQuantity.__radd__` |  | [OutcomesLevels](Pintrs/OutcomesLevels.lean#L41) | [PythonControl](Pintrs/PythonControl.lean) |
| `LogarithmicQuantity.__sub__` |  | [OutcomesLevels](Pintrs/OutcomesLevels.lean#L42) | [PythonControl](Pintrs/PythonControl.lean) |
| `LogarithmicQuantity.__rsub__` | [Levels](Pintrs/Levels.lean) |  | [PythonControl](Pintrs/PythonControl.lean) |
| `LogarithmicQuantity.__neg__` | [Levels](Pintrs/Levels.lean) |  | [PythonControl](Pintrs/PythonControl.lean) |
| `LogarithmicQuantity.__mul__` | [Levels](Pintrs/Levels.lean) |  | [PythonControl](Pintrs/PythonControl.lean) |
| `LogarithmicQuantity.__rmul__` | [Levels](Pintrs/Levels.lean) |  | [PythonControl](Pintrs/PythonControl.lean) |
| `LogarithmicQuantity.__truediv__` | [Levels](Pintrs/Levels.lean) |  | [PythonControl](Pintrs/PythonControl.lean) |
| `LogarithmicQuantity._comparison_key` | [Levels](Pintrs/Levels.lean) |  | [PythonControl](Pintrs/PythonControl.lean) |
| `LogarithmicQuantity.__eq__` | [Levels](Pintrs/Levels.lean) |  | [PythonControl](Pintrs/PythonControl.lean) |
| `LogarithmicQuantity._ordered_pair` |  | [OutcomesLevels](Pintrs/OutcomesLevels.lean#L43) | [PythonControl](Pintrs/PythonControl.lean) |
| `LogarithmicQuantity.__lt__` |  | [OutcomesLevels](Pintrs/OutcomesLevels.lean#L46) | [PythonControl](Pintrs/PythonControl.lean) |
| `LogarithmicQuantity.__le__` |  | [OutcomesLevels](Pintrs/OutcomesLevels.lean#L47) | [PythonControl](Pintrs/PythonControl.lean) |
| `LogarithmicQuantity.__gt__` |  | [OutcomesLevels](Pintrs/OutcomesLevels.lean#L48) | [PythonControl](Pintrs/PythonControl.lean) |
| `LogarithmicQuantity.__ge__` |  | [OutcomesLevels](Pintrs/OutcomesLevels.lean#L49) | [PythonControl](Pintrs/PythonControl.lean) |
| `LogarithmicQuantity.__hash__` | [Levels](Pintrs/Levels.lean) |  | [PythonControl](Pintrs/PythonControl.lean) |

## [python/pintrs/matplotlib_support.py](../python/pintrs/matplotlib_support.py)

| Definition | Typed extraction | Outcome contract | Control flow |
|---|---|---|---|
| `PintConverter.convert` |  | [OutcomesServices](Pintrs/OutcomesServices.lean#L26) | [PythonControl](Pintrs/PythonControl.lean) |
| `PintConverter.axisinfo` |  | [OutcomesServices](Pintrs/OutcomesServices.lean#L28) | [PythonControl](Pintrs/PythonControl.lean) |
| `PintConverter.default_units` |  | [OutcomesServices](Pintrs/OutcomesServices.lean#L29) | [PythonControl](Pintrs/PythonControl.lean) |
| `setup_matplotlib` |  | [OutcomesServices](Pintrs/OutcomesServices.lean#L31) | [PythonControl](Pintrs/PythonControl.lean) |

## [python/pintrs/numpy_support.py](../python/pintrs/numpy_support.py)

| Definition | Typed extraction | Outcome contract | Control flow |
|---|---|---|---|
| `implements` |  | [OutcomesArrayViews](Pintrs/OutcomesArrayViews.lean#L27) | [PythonControl](Pintrs/PythonControl.lean) |
| `implements.decorator` |  | [OutcomesArrayViews](Pintrs/OutcomesArrayViews.lean#L28) | [PythonControl](Pintrs/PythonControl.lean) |
| `_mag_of` |  | [OutcomesArrayViews](Pintrs/OutcomesArrayViews.lean#L30) | [PythonControl](Pintrs/PythonControl.lean) |
| `_unit_str_of` |  | [OutcomesArrayViews](Pintrs/OutcomesArrayViews.lean#L31) | [PythonControl](Pintrs/PythonControl.lean) |
| `_registry_of` |  | [OutcomesArrayViews](Pintrs/OutcomesArrayViews.lean#L32) | [PythonControl](Pintrs/PythonControl.lean) |
| `_first_registry` |  | [OutcomesArrayViews](Pintrs/OutcomesArrayViews.lean#L33) | [PythonControl](Pintrs/PythonControl.lean) |
| `_first_unit_of` |  | [OutcomesArrayViews](Pintrs/OutcomesArrayViews.lean#L36) | [PythonControl](Pintrs/PythonControl.lean) |
| `_unit_obj_of` |  | [OutcomesArrayViews](Pintrs/OutcomesArrayViews.lean#L37) | [PythonControl](Pintrs/PythonControl.lean) |
| `_convert_mag` | [Assignment](Pintrs/Assignment.lean) |  | [PythonControl](Pintrs/PythonControl.lean) |
| `_convert_real_magnitude` | [Arrays](Pintrs/Arrays.lean) |  | [PythonControl](Pintrs/PythonControl.lean) |
| `_bare_src` | [Assignment](Pintrs/Assignment.lean) |  | [PythonControl](Pintrs/PythonControl.lean) |
| `_align_operand` |  | [OutcomesArrayViews](Pintrs/OutcomesArrayViews.lean#L38) | [PythonControl](Pintrs/PythonControl.lean) |
| `_make_result` |  | [OutcomesArrayViews](Pintrs/OutcomesArrayViews.lean#L45) | [PythonControl](Pintrs/PythonControl.lean) |
| `_dispatch_array_function` |  | [OutcomesArrayViews](Pintrs/OutcomesArrayViews.lean#L48) | [PythonControl](Pintrs/PythonControl.lean) |
| `ArrayQuantity.__init__` |  | [OutcomesArrayViews](Pintrs/OutcomesArrayViews.lean#L50) | [PythonControl](Pintrs/PythonControl.lean) |
| `ArrayQuantity.magnitude` | [Arrays](Pintrs/Arrays.lean) |  | [PythonControl](Pintrs/PythonControl.lean) |
| `ArrayQuantity.m` | [Arrays](Pintrs/Arrays.lean) |  | [PythonControl](Pintrs/PythonControl.lean) |
| `ArrayQuantity.units` | [Arrays](Pintrs/Arrays.lean) |  | [PythonControl](Pintrs/PythonControl.lean) |
| `ArrayQuantity.units_str` | [Arrays](Pintrs/Arrays.lean) |  | [PythonControl](Pintrs/PythonControl.lean) |
| `ArrayQuantity.u` | [Arrays](Pintrs/Arrays.lean) |  | [PythonControl](Pintrs/PythonControl.lean) |
| `ArrayQuantity.dimensionality` |  | [OutcomesArrayViews](Pintrs/OutcomesArrayViews.lean#L53) | [PythonControl](Pintrs/PythonControl.lean) |
| `ArrayQuantity.dimensionless` |  | [OutcomesArrayViews](Pintrs/OutcomesArrayViews.lean#L54) | [PythonControl](Pintrs/PythonControl.lean) |
| `ArrayQuantity.unitless` |  | [OutcomesArrayViews](Pintrs/OutcomesArrayViews.lean#L55) | [PythonControl](Pintrs/PythonControl.lean) |
| `ArrayQuantity._REGISTRY` | [Arrays](Pintrs/Arrays.lean) |  | [PythonControl](Pintrs/PythonControl.lean) |
| `ArrayQuantity._repr_inline_` |  | [OutcomesArrayViews](Pintrs/OutcomesArrayViews.lean#L56) | [PythonControl](Pintrs/PythonControl.lean) |
| `ArrayQuantity.shape` | [Arrays](Pintrs/Arrays.lean) |  | [PythonControl](Pintrs/PythonControl.lean) |
| `ArrayQuantity.ndim` | [Arrays](Pintrs/Arrays.lean) |  | [PythonControl](Pintrs/PythonControl.lean) |
| `ArrayQuantity.dtype` |  | [OutcomesArrayViews](Pintrs/OutcomesArrayViews.lean#L63) | [PythonControl](Pintrs/PythonControl.lean) |
| `ArrayQuantity.T` |  | [OutcomesArrayViews](Pintrs/OutcomesArrayViews.lean#L64) | [PythonControl](Pintrs/PythonControl.lean) |
| `ArrayQuantity.flat` |  | [OutcomesArrayViews](Pintrs/OutcomesArrayViews.lean#L65) | [PythonControl](Pintrs/PythonControl.lean) |
| `ArrayQuantity.real` |  | [OutcomesArrayViews](Pintrs/OutcomesArrayViews.lean#L66) | [PythonControl](Pintrs/PythonControl.lean) |
| `ArrayQuantity.imag` |  | [OutcomesArrayViews](Pintrs/OutcomesArrayViews.lean#L67) | [PythonControl](Pintrs/PythonControl.lean) |
| `ArrayQuantity._coerce_units` |  | [OutcomesArrayViews](Pintrs/OutcomesArrayViews.lean#L68) | [PythonControl](Pintrs/PythonControl.lean) |
| `ArrayQuantity._convert_magnitude` | [ArrayAPI](Pintrs/ArrayAPI.lean) |  | [PythonControl](Pintrs/PythonControl.lean) |
| `ArrayQuantity._sampled_complex_conversion` |  | [OutcomesArrayViews](Pintrs/OutcomesArrayViews.lean#L69) | [PythonControl](Pintrs/PythonControl.lean) |
| `ArrayQuantity._sampled_complex_conversion.sample` |  | [OutcomesArrayViews](Pintrs/OutcomesArrayViews.lean#L81) | [PythonControl](Pintrs/PythonControl.lean) |
| `ArrayQuantity._ensure_multiplicative` |  | [OutcomesArrayViews](Pintrs/OutcomesArrayViews.lean#L83) | [PythonControl](Pintrs/PythonControl.lean) |
| `ArrayQuantity.m_as` | [ArrayAPI](Pintrs/ArrayAPI.lean) |  | [PythonControl](Pintrs/PythonControl.lean) |
| `ArrayQuantity.to` | [ArrayAPI](Pintrs/ArrayAPI.lean) |  | [PythonControl](Pintrs/PythonControl.lean) |
| `ArrayQuantity.ito` | [Arrays](Pintrs/Arrays.lean) |  | [PythonControl](Pintrs/PythonControl.lean) |
| `ArrayQuantity.to_base_units` |  | [OutcomesArrayViews](Pintrs/OutcomesArrayViews.lean#L87) | [PythonControl](Pintrs/PythonControl.lean) |
| `ArrayQuantity.to_root_units` |  | [OutcomesArrayViews](Pintrs/OutcomesArrayViews.lean#L89) | [PythonControl](Pintrs/PythonControl.lean) |
| `ArrayQuantity.to_compact` |  | [OutcomesArrayViews](Pintrs/OutcomesArrayViews.lean#L90) | [PythonControl](Pintrs/PythonControl.lean) |
| `ArrayQuantity.is_compatible_with` |  | [OutcomesArrayViews](Pintrs/OutcomesArrayViews.lean#L93) | [PythonControl](Pintrs/PythonControl.lean) |
| `ArrayQuantity.check` |  | [OutcomesArrayViews](Pintrs/OutcomesArrayViews.lean#L95) | [PythonControl](Pintrs/PythonControl.lean) |
| `ArrayQuantity.clip` |  | [OutcomesArrayViews](Pintrs/OutcomesArrayViews.lean#L97) | [PythonControl](Pintrs/PythonControl.lean) |
| `ArrayQuantity.sum` |  | [OutcomesArrayViews](Pintrs/OutcomesArrayViews.lean#L99) | [PythonControl](Pintrs/PythonControl.lean) |
| `ArrayQuantity.mean` |  | [OutcomesArrayViews](Pintrs/OutcomesArrayViews.lean#L100) | [PythonControl](Pintrs/PythonControl.lean) |
| `ArrayQuantity.reshape` |  | [OutcomesArrayViews](Pintrs/OutcomesArrayViews.lean#L101) | [PythonControl](Pintrs/PythonControl.lean) |
| `ArrayQuantity.flatten` |  | [OutcomesArrayViews](Pintrs/OutcomesArrayViews.lean#L103) | [PythonControl](Pintrs/PythonControl.lean) |
| `ArrayQuantity.ravel` |  | [OutcomesArrayViews](Pintrs/OutcomesArrayViews.lean#L104) | [PythonControl](Pintrs/PythonControl.lean) |
| `ArrayQuantity.squeeze` |  | [OutcomesArrayViews](Pintrs/OutcomesArrayViews.lean#L105) | [PythonControl](Pintrs/PythonControl.lean) |
| `ArrayQuantity.transpose` |  | [OutcomesArrayViews](Pintrs/OutcomesArrayViews.lean#L106) | [PythonControl](Pintrs/PythonControl.lean) |
| `ArrayQuantity.prod` |  | [OutcomesArrayViews](Pintrs/OutcomesArrayViews.lean#L107) | [PythonControl](Pintrs/PythonControl.lean) |
| `ArrayQuantity.tolist` |  | [OutcomesArrayViews](Pintrs/OutcomesArrayViews.lean#L109) | [PythonControl](Pintrs/PythonControl.lean) |
| `ArrayQuantity.fill` |  | [OutcomesArrayViews](Pintrs/OutcomesArrayViews.lean#L110) | [PythonControl](Pintrs/PythonControl.lean) |
| `ArrayQuantity._operand_in_self_units` | [Assignment](Pintrs/Assignment.lean) |  | [PythonControl](Pintrs/PythonControl.lean) |
| `ArrayQuantity.put` |  | [OutcomesArrayViews](Pintrs/OutcomesArrayViews.lean#L111) | [PythonControl](Pintrs/PythonControl.lean) |
| `ArrayQuantity.searchsorted` |  | [OutcomesArrayViews](Pintrs/OutcomesArrayViews.lean#L113) | [PythonControl](Pintrs/PythonControl.lean) |
| `ArrayQuantity.dot` |  | [OutcomesArrayViews](Pintrs/OutcomesArrayViews.lean#L115) | [PythonControl](Pintrs/PythonControl.lean) |
| `ArrayQuantity.copy` |  | [OutcomesArrayViews](Pintrs/OutcomesArrayViews.lean#L117) | [PythonControl](Pintrs/PythonControl.lean) |
| `ArrayQuantity.__len__` |  | [OutcomesArrayViews](Pintrs/OutcomesArrayViews.lean#L118) | [PythonControl](Pintrs/PythonControl.lean) |
| `ArrayQuantity.__getitem__` |  | [OutcomesArrayViews](Pintrs/OutcomesArrayViews.lean#L119) | [PythonControl](Pintrs/PythonControl.lean) |
| `ArrayQuantity.__setitem__` | [Assignment](Pintrs/Assignment.lean) |  | [PythonControl](Pintrs/PythonControl.lean) |
| `ArrayQuantity.__iter__` |  | [OutcomesArrayViews](Pintrs/OutcomesArrayViews.lean#L121) | [PythonControl](Pintrs/PythonControl.lean) |
| `ArrayQuantity.__repr__` |  | [OutcomesArrayViews](Pintrs/OutcomesArrayViews.lean#L123) | [PythonControl](Pintrs/PythonControl.lean) |
| `ArrayQuantity.__str__` |  | [OutcomesArrayViews](Pintrs/OutcomesArrayViews.lean#L125) | [PythonControl](Pintrs/PythonControl.lean) |
| `ArrayQuantity.__neg__` |  | [OutcomesArrayViews](Pintrs/OutcomesArrayViews.lean#L126) | [PythonControl](Pintrs/PythonControl.lean) |
| `ArrayQuantity.__abs__` |  | [OutcomesArrayViews](Pintrs/OutcomesArrayViews.lean#L127) | [PythonControl](Pintrs/PythonControl.lean) |
| `ArrayQuantity.conjugate` |  | [OutcomesArrayViews](Pintrs/OutcomesArrayViews.lean#L128) | [PythonControl](Pintrs/PythonControl.lean) |
| `ArrayQuantity._wrap` |  | [OutcomesArrayViews](Pintrs/OutcomesArrayViews.lean#L129) | [PythonControl](Pintrs/PythonControl.lean) |
| `ArrayQuantity._combine_units` |  | [OutcomesArrayViews](Pintrs/OutcomesArrayViews.lean#L130) | [PythonControl](Pintrs/PythonControl.lean) |
| `ArrayQuantity._get_other_mag_and_units` |  | [OutcomesArrayViews](Pintrs/OutcomesArrayViews.lean#L133) | [PythonControl](Pintrs/PythonControl.lean) |
| `ArrayQuantity._dimensionless_factor` |  | [OutcomesArrayOperators](Pintrs/OutcomesArrayOperators.lean#L34) | [PythonControl](Pintrs/PythonControl.lean) |
| `ArrayQuantity._bare_base_magnitude` |  | [OutcomesArrayOperators](Pintrs/OutcomesArrayOperators.lean#L36) | [PythonControl](Pintrs/PythonControl.lean) |
| `ArrayQuantity._bare_compare_magnitude` |  | [OutcomesArrayOperators](Pintrs/OutcomesArrayOperators.lean#L37) | [PythonControl](Pintrs/PythonControl.lean) |
| `ArrayQuantity.__add__` |  | [OutcomesArrayOperators](Pintrs/OutcomesArrayOperators.lean#L39) | [PythonControl](Pintrs/PythonControl.lean) |
| `ArrayQuantity.__radd__` |  | [OutcomesArrayOperators](Pintrs/OutcomesArrayOperators.lean#L40) | [PythonControl](Pintrs/PythonControl.lean) |
| `ArrayQuantity.__sub__` |  | [OutcomesArrayOperators](Pintrs/OutcomesArrayOperators.lean#L41) | [PythonControl](Pintrs/PythonControl.lean) |
| `ArrayQuantity.__rsub__` |  | [OutcomesArrayOperators](Pintrs/OutcomesArrayOperators.lean#L42) | [PythonControl](Pintrs/PythonControl.lean) |
| `ArrayQuantity.__mul__` |  | [OutcomesArrayOperators](Pintrs/OutcomesArrayOperators.lean#L44) | [PythonControl](Pintrs/PythonControl.lean) |
| `ArrayQuantity.__rmul__` |  | [OutcomesArrayOperators](Pintrs/OutcomesArrayOperators.lean#L45) | [PythonControl](Pintrs/PythonControl.lean) |
| `ArrayQuantity.__truediv__` |  | [OutcomesArrayOperators](Pintrs/OutcomesArrayOperators.lean#L46) | [PythonControl](Pintrs/PythonControl.lean) |
| `ArrayQuantity.__rtruediv__` |  | [OutcomesArrayOperators](Pintrs/OutcomesArrayOperators.lean#L48) | [PythonControl](Pintrs/PythonControl.lean) |
| `ArrayQuantity.__floordiv__` |  | [OutcomesArrayOperators](Pintrs/OutcomesArrayOperators.lean#L51) | [PythonControl](Pintrs/PythonControl.lean) |
| `ArrayQuantity.__rfloordiv__` |  | [OutcomesArrayOperators](Pintrs/OutcomesArrayOperators.lean#L54) | [PythonControl](Pintrs/PythonControl.lean) |
| `ArrayQuantity.__mod__` |  | [OutcomesArrayOperators](Pintrs/OutcomesArrayOperators.lean#L55) | [PythonControl](Pintrs/PythonControl.lean) |
| `ArrayQuantity.__rmod__` |  | [OutcomesArrayOperators](Pintrs/OutcomesArrayOperators.lean#L59) | [PythonControl](Pintrs/PythonControl.lean) |
| `ArrayQuantity.__divmod__` |  | [OutcomesArrayOperators](Pintrs/OutcomesArrayOperators.lean#L60) | [PythonControl](Pintrs/PythonControl.lean) |
| `ArrayQuantity.__rdivmod__` |  | [OutcomesArrayOperators](Pintrs/OutcomesArrayOperators.lean#L61) | [PythonControl](Pintrs/PythonControl.lean) |
| `ArrayQuantity.__pow__` |  | [OutcomesArrayOperators](Pintrs/OutcomesArrayOperators.lean#L62) | [PythonControl](Pintrs/PythonControl.lean) |
| `ArrayQuantity.__rpow__` |  | [OutcomesArrayOperators](Pintrs/OutcomesArrayOperators.lean#L70) | [PythonControl](Pintrs/PythonControl.lean) |
| `ArrayQuantity.__matmul__` |  | [OutcomesArrayOperators](Pintrs/OutcomesArrayOperators.lean#L72) | [PythonControl](Pintrs/PythonControl.lean) |
| `ArrayQuantity.__rmatmul__` |  | [OutcomesArrayOperators](Pintrs/OutcomesArrayOperators.lean#L73) | [PythonControl](Pintrs/PythonControl.lean) |
| `ArrayQuantity.__eq__` |  | [OutcomesArrayOperators](Pintrs/OutcomesArrayOperators.lean#L75) | [PythonControl](Pintrs/PythonControl.lean) |
| `ArrayQuantity.__ne__` |  | [OutcomesArrayOperators](Pintrs/OutcomesArrayOperators.lean#L83) | [PythonControl](Pintrs/PythonControl.lean) |
| `ArrayQuantity._align_to_self` |  | [OutcomesArrayOperators](Pintrs/OutcomesArrayOperators.lean#L85) | [PythonControl](Pintrs/PythonControl.lean) |
| `ArrayQuantity._offset_additive` |  | [OutcomesArrayOperators](Pintrs/OutcomesArrayOperators.lean#L87) | [PythonControl](Pintrs/PythonControl.lean) |
| `ArrayQuantity._order` | [Alignment](Pintrs/Alignment.lean) | [OutcomesArrayOperators](Pintrs/OutcomesArrayOperators.lean#L93) | [PythonControl](Pintrs/PythonControl.lean) |
| `ArrayQuantity.__lt__` |  | [OutcomesArrayOperators](Pintrs/OutcomesArrayOperators.lean#L96) | [PythonControl](Pintrs/PythonControl.lean) |
| `ArrayQuantity.__le__` |  | [OutcomesArrayOperators](Pintrs/OutcomesArrayOperators.lean#L97) | [PythonControl](Pintrs/PythonControl.lean) |
| `ArrayQuantity.__gt__` |  | [OutcomesArrayOperators](Pintrs/OutcomesArrayOperators.lean#L98) | [PythonControl](Pintrs/PythonControl.lean) |
| `ArrayQuantity.__ge__` |  | [OutcomesArrayOperators](Pintrs/OutcomesArrayOperators.lean#L99) | [PythonControl](Pintrs/PythonControl.lean) |
| `ArrayQuantity.__bool__` |  | [OutcomesArrayOperators](Pintrs/OutcomesArrayOperators.lean#L100) | [PythonControl](Pintrs/PythonControl.lean) |
| `ArrayQuantity.__array__` |  | [OutcomesArrayOperators](Pintrs/OutcomesArrayOperators.lean#L101) | [PythonControl](Pintrs/PythonControl.lean) |
| `ArrayQuantity.astype` |  | [OutcomesArrayOperators](Pintrs/OutcomesArrayOperators.lean#L103) | [PythonControl](Pintrs/PythonControl.lean) |
| `ArrayQuantity._angle_convert` |  | [OutcomesUfunc](Pintrs/OutcomesUfunc.lean#L27) | [PythonControl](Pintrs/PythonControl.lean) |
| `ArrayQuantity._ufunc_output_units` |  | [OutcomesUfunc](Pintrs/OutcomesUfunc.lean#L31) | [PythonControl](Pintrs/PythonControl.lean) |
| `ArrayQuantity._check_additive_compat` |  | [OutcomesUfunc](Pintrs/OutcomesUfunc.lean#L37) | [PythonControl](Pintrs/PythonControl.lean), [AlignmentStep](Pintrs/AlignmentStep.lean) |
| `ArrayQuantity._require_dimensionless_operand` |  | [OutcomesUfunc](Pintrs/OutcomesUfunc.lean#L45) | [PythonControl](Pintrs/PythonControl.lean) |
| `ArrayQuantity._check_trig_units` |  | [OutcomesUfunc](Pintrs/OutcomesUfunc.lean#L49) | [PythonControl](Pintrs/PythonControl.lean) |
| `ArrayQuantity.__array_ufunc__` |  | [OutcomesUfunc](Pintrs/OutcomesUfunc.lean#L56) | [PythonControl](Pintrs/PythonControl.lean), [Prerequisites](Pintrs/Prerequisites.lean) |
| `ArrayQuantity.__array_function__` |  | [OutcomesUfunc](Pintrs/OutcomesUfunc.lean#L77) | [PythonControl](Pintrs/PythonControl.lean) |
| `_linspace_impl` |  | [OutcomesArrayCreation](Pintrs/OutcomesArrayCreation.lean#L54) | [PythonControl](Pintrs/PythonControl.lean) |
| `_logspace_impl` |  | [OutcomesArrayCreation](Pintrs/OutcomesArrayCreation.lean#L60) | [PythonControl](Pintrs/PythonControl.lean) |
| `_geomspace_impl` |  | [OutcomesArrayCreation](Pintrs/OutcomesArrayCreation.lean#L62) | [PythonControl](Pintrs/PythonControl.lean) |
| `_full_impl` |  | [OutcomesArrayCreation](Pintrs/OutcomesArrayCreation.lean#L64) | [PythonControl](Pintrs/PythonControl.lean) |
| `_full_like_impl` |  | [OutcomesArrayCreation](Pintrs/OutcomesArrayCreation.lean#L66) | [PythonControl](Pintrs/PythonControl.lean) |
| `_zeros_like_impl` |  | [OutcomesArrayCreation](Pintrs/OutcomesArrayCreation.lean#L72) | [PythonControl](Pintrs/PythonControl.lean) |
| `_ones_like_impl` |  | [OutcomesArrayCreation](Pintrs/OutcomesArrayCreation.lean#L74) | [PythonControl](Pintrs/PythonControl.lean) |
| `_empty_like_impl` |  | [OutcomesArrayCreation](Pintrs/OutcomesArrayCreation.lean#L76) | [PythonControl](Pintrs/PythonControl.lean) |
| `_broadcast_to_impl` |  | [OutcomesArrayCreation](Pintrs/OutcomesArrayCreation.lean#L78) | [PythonControl](Pintrs/PythonControl.lean) |
| `_append_impl` |  | [OutcomesArrayCreation](Pintrs/OutcomesArrayCreation.lean#L79) | [PythonControl](Pintrs/PythonControl.lean) |
| `_concatenate_impl` |  | [OutcomesArrayCreation](Pintrs/OutcomesArrayCreation.lean#L84) | [PythonControl](Pintrs/PythonControl.lean) |
| `_stack_impl` |  | [OutcomesArrayCreation](Pintrs/OutcomesArrayCreation.lean#L86) | [PythonControl](Pintrs/PythonControl.lean) |
| `_where_impl` |  | [OutcomesArrayCreation](Pintrs/OutcomesArrayCreation.lean#L87) | [PythonControl](Pintrs/PythonControl.lean) |
| `_clip_impl` |  | [OutcomesArrayCreation](Pintrs/OutcomesArrayCreation.lean#L92) | [PythonControl](Pintrs/PythonControl.lean) |
| `_around_impl` |  | [OutcomesArrayCreation](Pintrs/OutcomesArrayCreation.lean#L96) | [PythonControl](Pintrs/PythonControl.lean) |
| `_fix_impl` |  | [OutcomesArrayCreation](Pintrs/OutcomesArrayCreation.lean#L98) | [PythonControl](Pintrs/PythonControl.lean) |
| `_average_impl` |  | [OutcomesArrayCreation](Pintrs/OutcomesArrayCreation.lean#L100) | [PythonControl](Pintrs/PythonControl.lean) |
| `_insert_impl` |  | [OutcomesArrayCreation](Pintrs/OutcomesArrayCreation.lean#L104) | [PythonControl](Pintrs/PythonControl.lean) |
| `_nan_to_num_impl` |  | [OutcomesArrayCreation](Pintrs/OutcomesArrayCreation.lean#L106) | [PythonControl](Pintrs/PythonControl.lean) |
| `_nan_to_num_impl._repl` |  | [OutcomesArrayCreation](Pintrs/OutcomesArrayCreation.lean#L110) | [PythonControl](Pintrs/PythonControl.lean) |
| `_make_unary_reducer` |  | [OutcomesArrayCreation](Pintrs/OutcomesArrayCreation.lean#L113) | [PythonControl](Pintrs/PythonControl.lean) |
| `_make_unary_reducer._impl` |  | [OutcomesArrayCreation](Pintrs/OutcomesArrayCreation.lean#L114) | [PythonControl](Pintrs/PythonControl.lean) |
| `_var_unit_transform` |  | [OutcomesArrayCreation](Pintrs/OutcomesArrayCreation.lean#L117) | [PythonControl](Pintrs/PythonControl.lean) |
| `_make_pass_through` |  | [OutcomesArrayCreation](Pintrs/OutcomesArrayCreation.lean#L119) | [PythonControl](Pintrs/PythonControl.lean) |
| `_make_pass_through._impl` |  | [OutcomesArrayCreation](Pintrs/OutcomesArrayCreation.lean#L120) | [PythonControl](Pintrs/PythonControl.lean) |
| `_cumprod_impl` |  | [OutcomesArrayFunctions](Pintrs/OutcomesArrayFunctions.lean#L51) | [PythonControl](Pintrs/PythonControl.lean) |
| `_binary_product_handler` |  | [OutcomesArrayFunctions](Pintrs/OutcomesArrayFunctions.lean#L55) | [PythonControl](Pintrs/PythonControl.lean) |
| `_binary_product_handler._impl` |  | [OutcomesArrayFunctions](Pintrs/OutcomesArrayFunctions.lean#L56) | [PythonControl](Pintrs/PythonControl.lean) |
| `_norm_impl` |  | [OutcomesArrayFunctions](Pintrs/OutcomesArrayFunctions.lean#L60) | [PythonControl](Pintrs/PythonControl.lean) |
| `_trapezoid_impl` |  | [OutcomesArrayFunctions](Pintrs/OutcomesArrayFunctions.lean#L62) | [PythonControl](Pintrs/PythonControl.lean) |
| `_einsum_impl` |  | [OutcomesArrayFunctions](Pintrs/OutcomesArrayFunctions.lean#L67) | [PythonControl](Pintrs/PythonControl.lean) |
| `_unwrap_impl` |  | [OutcomesArrayFunctions](Pintrs/OutcomesArrayFunctions.lean#L72) | [PythonControl](Pintrs/PythonControl.lean) |
| `_searchsorted_free_impl` |  | [OutcomesArrayFunctions](Pintrs/OutcomesArrayFunctions.lean#L74) | [PythonControl](Pintrs/PythonControl.lean) |
| `_diff_impl` |  | [OutcomesArrayFunctions](Pintrs/OutcomesArrayFunctions.lean#L77) | [PythonControl](Pintrs/PythonControl.lean) |
| `_ediff1d_impl` |  | [OutcomesArrayFunctions](Pintrs/OutcomesArrayFunctions.lean#L81) | [PythonControl](Pintrs/PythonControl.lean) |
| `_gradient_impl` |  | [OutcomesArrayFunctions](Pintrs/OutcomesArrayFunctions.lean#L84) | [PythonControl](Pintrs/PythonControl.lean) |
| `_gradient_impl._out_unit` |  | [OutcomesArrayFunctions](Pintrs/OutcomesArrayFunctions.lean#L90) | [PythonControl](Pintrs/PythonControl.lean) |
| `_interp_impl` |  | [OutcomesArrayFunctions](Pintrs/OutcomesArrayFunctions.lean#L92) | [PythonControl](Pintrs/PythonControl.lean) |
| `_convolve_impl` |  | [OutcomesArrayFunctions](Pintrs/OutcomesArrayFunctions.lean#L98) | [PythonControl](Pintrs/PythonControl.lean) |
| `_pad_impl` |  | [OutcomesArrayFunctions](Pintrs/OutcomesArrayFunctions.lean#L102) | [PythonControl](Pintrs/PythonControl.lean) |
| `_pad_impl._pad_val` |  | [OutcomesArrayFunctions](Pintrs/OutcomesArrayFunctions.lean#L106) | [PythonControl](Pintrs/PythonControl.lean) |
| `_compress_impl` |  | [OutcomesArrayFunctions](Pintrs/OutcomesArrayFunctions.lean#L107) | [PythonControl](Pintrs/PythonControl.lean) |
| `_unique_impl` |  | [OutcomesArrayFunctions](Pintrs/OutcomesArrayFunctions.lean#L109) | [PythonControl](Pintrs/PythonControl.lean) |
| `_make_stack_impl` |  | [OutcomesArrayFunctions](Pintrs/OutcomesArrayFunctions.lean#L113) | [PythonControl](Pintrs/PythonControl.lean) |
| `_make_stack_impl._impl` |  | [OutcomesArrayFunctions](Pintrs/OutcomesArrayFunctions.lean#L114) | [PythonControl](Pintrs/PythonControl.lean) |
| `_split_impl` |  | [OutcomesArrayFunctions](Pintrs/OutcomesArrayFunctions.lean#L117) | [PythonControl](Pintrs/PythonControl.lean) |
| `_array_split_impl` |  | [OutcomesArrayFunctions](Pintrs/OutcomesArrayFunctions.lean#L118) | [PythonControl](Pintrs/PythonControl.lean) |
| `_nanpercentile_impl` |  | [OutcomesArrayFunctions](Pintrs/OutcomesArrayFunctions.lean#L119) | [PythonControl](Pintrs/PythonControl.lean) |
| `_nanquantile_impl` |  | [OutcomesArrayFunctions](Pintrs/OutcomesArrayFunctions.lean#L120) | [PythonControl](Pintrs/PythonControl.lean) |
| `_product_unit` | [ProductUnits](Pintrs/ProductUnits.lean) |  | [PythonControl](Pintrs/PythonControl.lean) |
| `_masked_product_unit` | [ProductUnits](Pintrs/ProductUnits.lean) |  | [PythonControl](Pintrs/PythonControl.lean) |
| `_prod_impl` |  | [OutcomesArrayFunctions](Pintrs/OutcomesArrayFunctions.lean#L121) | [PythonControl](Pintrs/PythonControl.lean), [Prerequisites](Pintrs/Prerequisites.lean) |
| `_result_type_impl` |  | [OutcomesArrayFunctions](Pintrs/OutcomesArrayFunctions.lean#L127) | [PythonControl](Pintrs/PythonControl.lean) |
| `_may_share_memory_impl` |  | [OutcomesArrayFunctions](Pintrs/OutcomesArrayFunctions.lean#L128) | [PythonControl](Pintrs/PythonControl.lean) |
| `_shares_memory_impl` |  | [OutcomesArrayFunctions](Pintrs/OutcomesArrayFunctions.lean#L129) | [PythonControl](Pintrs/PythonControl.lean) |
| `_array_equal_impl` |  | [OutcomesArrayFunctions](Pintrs/OutcomesArrayFunctions.lean#L130) | [PythonControl](Pintrs/PythonControl.lean) |
| `_allclose_impl` |  | [OutcomesArrayFunctions](Pintrs/OutcomesArrayFunctions.lean#L135) | [PythonControl](Pintrs/PythonControl.lean) |
| `_isclose_impl` |  | [OutcomesArrayFunctions](Pintrs/OutcomesArrayFunctions.lean#L136) | [PythonControl](Pintrs/PythonControl.lean) |
| `_ArrayQuantityUnavailable.__init__` |  | [OutcomesArrayFunctions](Pintrs/OutcomesArrayFunctions.lean#L137) | [PythonControl](Pintrs/PythonControl.lean) |

## [python/pintrs/pandas_support.py](../python/pintrs/pandas_support.py)

| Definition | Typed extraction | Outcome contract | Control flow |
|---|---|---|---|
| `PintDtype.__init__` |  | [OutcomesPandas](Pintrs/OutcomesPandas.lean#L14) | [PythonControl](Pintrs/PythonControl.lean) |
| `PintDtype.name` |  | [OutcomesPandas](Pintrs/OutcomesPandas.lean#L16) | [PythonControl](Pintrs/PythonControl.lean) |
| `PintDtype.units` | [Pandas](Pintrs/Pandas.lean) |  | [PythonControl](Pintrs/PythonControl.lean) |
| `PintDtype.registry` | [Pandas](Pintrs/Pandas.lean) |  | [PythonControl](Pintrs/PythonControl.lean) |
| `PintDtype.construct_array_type` |  | [OutcomesPandas](Pintrs/OutcomesPandas.lean#L17) | [PythonControl](Pintrs/PythonControl.lean) |
| `PintDtype.construct_from_string` |  | [OutcomesPandas](Pintrs/OutcomesPandas.lean#L18) | [PythonControl](Pintrs/PythonControl.lean) |
| `PintDtype.__repr__` |  | [OutcomesPandas](Pintrs/OutcomesPandas.lean#L21) | [PythonControl](Pintrs/PythonControl.lean) |
| `PintDtype.__str__` |  | [OutcomesPandas](Pintrs/OutcomesPandas.lean#L22) | [PythonControl](Pintrs/PythonControl.lean) |
| `PintDtype.__hash__` |  | [OutcomesPandas](Pintrs/OutcomesPandas.lean#L23) | [PythonControl](Pintrs/PythonControl.lean) |
| `PintDtype.__eq__` |  | [OutcomesPandas](Pintrs/OutcomesPandas.lean#L24) | [PythonControl](Pintrs/PythonControl.lean) |
| `PintArray.__init__` |  | [OutcomesPandas](Pintrs/OutcomesPandas.lean#L26) | [PythonControl](Pintrs/PythonControl.lean) |
| `PintArray._from_sequence` |  | [OutcomesPandas](Pintrs/OutcomesPandas.lean#L29) | [PythonControl](Pintrs/PythonControl.lean) |
| `PintArray._from_factorized` |  | [OutcomesPandas](Pintrs/OutcomesPandas.lean#L35) | [PythonControl](Pintrs/PythonControl.lean) |
| `PintArray.dtype` | [Pandas](Pintrs/Pandas.lean) |  | [PythonControl](Pintrs/PythonControl.lean) |
| `PintArray.units` | [Pandas](Pintrs/Pandas.lean) |  | [PythonControl](Pintrs/PythonControl.lean) |
| `PintArray.registry` | [Pandas](Pintrs/Pandas.lean) |  | [PythonControl](Pintrs/PythonControl.lean) |
| `PintArray.__len__` |  | [OutcomesPandas](Pintrs/OutcomesPandas.lean#L36) | [PythonControl](Pintrs/PythonControl.lean) |
| `PintArray.__getitem__` |  | [OutcomesPandas](Pintrs/OutcomesPandas.lean#L37) | [PythonControl](Pintrs/PythonControl.lean) |
| `PintArray.__setitem__` |  | [OutcomesPandas](Pintrs/OutcomesPandas.lean#L40) | [PythonControl](Pintrs/PythonControl.lean) |
| `PintArray.__repr__` |  | [OutcomesPandas](Pintrs/OutcomesPandas.lean#L43) | [PythonControl](Pintrs/PythonControl.lean) |
| `PintArray.isna` |  | [OutcomesPandas](Pintrs/OutcomesPandas.lean#L45) | [PythonControl](Pintrs/PythonControl.lean) |
| `PintArray.take` | [Pandas](Pintrs/Pandas.lean) |  | [PythonControl](Pintrs/PythonControl.lean) |
| `PintArray.copy` |  | [OutcomesPandas](Pintrs/OutcomesPandas.lean#L46) | [PythonControl](Pintrs/PythonControl.lean) |
| `PintArray._concat_same_type` |  | [OutcomesPandas](Pintrs/OutcomesPandas.lean#L47) | [PythonControl](Pintrs/PythonControl.lean) |
| `PintArray._values_for_factorize` |  | [OutcomesPandas](Pintrs/OutcomesPandas.lean#L50) | [PythonControl](Pintrs/PythonControl.lean) |
| `PintArray._reduce` |  | [OutcomesPandas](Pintrs/OutcomesPandas.lean#L51) | [PythonControl](Pintrs/PythonControl.lean) |
| `PintArray.__array__` |  | [OutcomesPandas](Pintrs/OutcomesPandas.lean#L56) | [PythonControl](Pintrs/PythonControl.lean) |
| `PintArray.to` | [Pandas](Pintrs/Pandas.lean) |  | [PythonControl](Pintrs/PythonControl.lean) |
| `register_pintrs_pandas` |  | [OutcomesPandas](Pintrs/OutcomesPandas.lean#L57) | [PythonControl](Pintrs/PythonControl.lean) |
| `_PintDtypeUnavailable.__init__` |  | [OutcomesPandas](Pintrs/OutcomesPandas.lean#L58) | [PythonControl](Pintrs/PythonControl.lean) |
| `_PintArrayUnavailable.__init__` |  | [OutcomesPandas](Pintrs/OutcomesPandas.lean#L59) | [PythonControl](Pintrs/PythonControl.lean) |

## [python/pintrs/system.py](../python/pintrs/system.py)

| Definition | Typed extraction | Outcome contract | Control flow |
|---|---|---|---|
| `System.__init__` |  | [OutcomesGroups](Pintrs/OutcomesGroups.lean#L65) | [PythonControl](Pintrs/PythonControl.lean) |
| `System.add_rule` |  | [OutcomesGroups](Pintrs/OutcomesGroups.lean#L67) | [PythonControl](Pintrs/PythonControl.lean) |
| `System.remove_rule` |  | [OutcomesGroups](Pintrs/OutcomesGroups.lean#L68) | [PythonControl](Pintrs/PythonControl.lean) |
| `System.rules` | [Systems](Pintrs/Systems.lean) |  | [PythonControl](Pintrs/PythonControl.lean) |
| `System.base_units` | [Systems](Pintrs/Systems.lean) |  | [PythonControl](Pintrs/PythonControl.lean) |
| `System.preferred_unit_for` | [Systems](Pintrs/Systems.lean) |  | [PythonControl](Pintrs/PythonControl.lean) |
| `System.get_rule` | [Systems](Pintrs/Systems.lean) |  | [PythonControl](Pintrs/PythonControl.lean) |
| `System.convert` | [Systems](Pintrs/Systems.lean) |  | [PythonControl](Pintrs/PythonControl.lean) |
| `System.__repr__` |  | [OutcomesGroups](Pintrs/OutcomesGroups.lean#L69) | [PythonControl](Pintrs/PythonControl.lean) |
| `System.__contains__` | [Systems](Pintrs/Systems.lean) |  | [PythonControl](Pintrs/PythonControl.lean) |
| `System.get` |  | [OutcomesGroups](Pintrs/OutcomesGroups.lean#L70) | [PythonControl](Pintrs/PythonControl.lean) |
| `System.from_lines` |  | [OutcomesGroups](Pintrs/OutcomesGroups.lean#L71) | [PythonControl](Pintrs/PythonControl.lean) |
| `_build_builtin_systems` |  | [OutcomesGroups](Pintrs/OutcomesGroups.lean#L76) | [PythonControl](Pintrs/PythonControl.lean) |

## [python/pintrs/testing.py](../python/pintrs/testing.py)

| Definition | Typed extraction | Outcome contract | Control flow |
|---|---|---|---|
| `assert_equal` |  | [OutcomesServices](Pintrs/OutcomesServices.lean#L10) | [PythonControl](Pintrs/PythonControl.lean) |
| `assert_allclose` |  | [OutcomesServices](Pintrs/OutcomesServices.lean#L14) | [PythonControl](Pintrs/PythonControl.lean) |

## [src/array_quantity.rs](../src/array_quantity.rs)

| Definition | Typed extraction | Outcome contract | Control flow |
|---|---|---|---|
| `np_mul_scalar` | [NativeOps](Pintrs/NativeOps.lean) |  |  |
| `convert_array_magnitude` | [Conversion](Pintrs/Conversion.lean) |  |  |
| `PyArrayQuantity::ensure_multiplicative` | [NativeOps](Pintrs/NativeOps.lean) |  |  |
| `PyArrayQuantity::rebuild` | [NativeOps](Pintrs/NativeOps.lean) |  |  |
| `PyArrayQuantity::wrap` | [NativeOps](Pintrs/NativeOps.lean) |  |  |
| `PyArrayQuantity::conversion_factor_from` | [NativeOps](Pintrs/NativeOps.lean) |  |  |
| `PyArrayQuantity::add_sub` | [NativeOps](Pintrs/NativeOps.lean) |  |  |
| `PyArrayQuantity::can_add_directly` | [NativeOps](Pintrs/NativeOps.lean) |  |  |
| `PyArrayQuantity::new` | [Objects](Pintrs/Objects.lean) |  |  |
| `PyArrayQuantity::magnitude` | [NativeOps](Pintrs/NativeOps.lean) |  |  |
| `PyArrayQuantity::m` | [NativeOps](Pintrs/NativeOps.lean) |  |  |
| `PyArrayQuantity::units` | [NativeOps](Pintrs/NativeOps.lean) |  |  |
| `PyArrayQuantity::u` | [NativeOps](Pintrs/NativeOps.lean) |  |  |
| `PyArrayQuantity::units_str` | [NativeOps](Pintrs/NativeOps.lean) |  |  |
| `PyArrayQuantity::_units_str` | [NativeOps](Pintrs/NativeOps.lean) |  |  |
| `PyArrayQuantity::shape` | [NativeOps](Pintrs/NativeOps.lean) |  |  |
| `PyArrayQuantity::ndim` | [NativeOps](Pintrs/NativeOps.lean) |  |  |
| `PyArrayQuantity::dtype` | [Objects](Pintrs/Objects.lean) |  |  |
| `PyArrayQuantity::dimensionality` | [DisplayAPI](Pintrs/DisplayAPI.lean), [NativeOps](Pintrs/NativeOps.lean) |  |  |
| `PyArrayQuantity::dimensionless` | [NativeOps](Pintrs/NativeOps.lean) |  |  |
| `PyArrayQuantity::_registry` | [Objects](Pintrs/Objects.lean) |  |  |
| `PyArrayQuantity::_REGISTRY` | [Objects](Pintrs/Objects.lean) |  |  |
| `PyArrayQuantity::to` | [Bindings](Pintrs/Bindings.lean) |  |  |
| `PyArrayQuantity::m_as` | [Bindings](Pintrs/Bindings.lean) |  |  |
| `PyArrayQuantity::to_base_units` | [Bindings](Pintrs/Bindings.lean) |  |  |
| `PyArrayQuantity::sum` | [NativeOps](Pintrs/NativeOps.lean) |  |  |
| `PyArrayQuantity::mean` | [NativeOps](Pintrs/NativeOps.lean) |  |  |
| `PyArrayQuantity::__len__` | [NativeOps](Pintrs/NativeOps.lean) |  |  |
| `PyArrayQuantity::__repr__` | [DisplayAPI](Pintrs/DisplayAPI.lean) |  |  |
| `PyArrayQuantity::__str__` | [DisplayAPI](Pintrs/DisplayAPI.lean) |  |  |
| `PyArrayQuantity::__mul__` | [NativeOps](Pintrs/NativeOps.lean) |  |  |
| `PyArrayQuantity::__rmul__` | [NativeOps](Pintrs/NativeOps.lean) |  |  |
| `PyArrayQuantity::__add__` | [NativeOps](Pintrs/NativeOps.lean) |  |  |
| `PyArrayQuantity::__radd__` | [NativeOps](Pintrs/NativeOps.lean) |  |  |
| `PyArrayQuantity::__sub__` | [NativeOps](Pintrs/NativeOps.lean) |  |  |
| `PyArrayQuantity::__rsub__` | [NativeOps](Pintrs/NativeOps.lean) |  |  |
| `PyArrayQuantity::__truediv__` | [NativeOps](Pintrs/NativeOps.lean) |  |  |
| `PyArrayQuantity::__rtruediv__` | [NativeOps](Pintrs/NativeOps.lean) |  |  |
| `PyArrayQuantity::copy` | [NativeOps](Pintrs/NativeOps.lean) |  |  |
| `PyArrayQuantity::__getitem__` | [Views](Pintrs/Views.lean) |  |  |
| `PyArrayQuantity::__setitem__` | [Assignment](Pintrs/Assignment.lean) |  |  |
| `PyArrayQuantity::__neg__` | [NativeOps](Pintrs/NativeOps.lean) |  |  |
| `PyArrayQuantity::__iter__` | [Iteration](Pintrs/Iteration.lean) |  |  |
| `PyArrayQuantity::reshape` | [Views](Pintrs/Views.lean) |  |  |
| `PyArrayQuantity::is_compatible_with` | [Views](Pintrs/Views.lean) |  |  |

## [src/errors.rs](../src/errors.rs)

| Definition | Typed extraction | Outcome contract | Control flow |
|---|---|---|---|
| `PintError::fmt::Display::fmt` | [ModuleAPI](Pintrs/ModuleAPI.lean) |  |  |

## [src/lib.rs](../src/lib.rs)

| Definition | Typed extraction | Outcome contract | Control flow |
|---|---|---|---|
| `to_py_err` | [Exceptions](Pintrs/Exceptions.lean) |  |  |
| `PintResult::PintResultExt::to_py` | [Exceptions](Pintrs/Exceptions.lean) |  |  |
| `PyUnitRegistry::array_conversion` | [Bindings](Pintrs/Bindings.lean) |  |  |
| `PyUnitRegistry::new` | [Objects](Pintrs/Objects.lean) |  |  |
| `PyUnitRegistry::f64_quantity` | [Factory](Pintrs/Factory.lean) |  |  |
| `PyUnitRegistry::quantity` | [Factory](Pintrs/Factory.lean) |  |  |
| `PyUnitRegistry::unit` | [Public](Pintrs/Public.lean) |  |  |
| `PyUnitRegistry::parse_expression` | [Factory](Pintrs/Factory.lean) |  |  |
| `PyUnitRegistry::parse_units` | [Public](Pintrs/Public.lean) |  |  |
| `PyUnitRegistry::convert_val` | [Public](Pintrs/Public.lean) |  |  |
| `PyUnitRegistry::_convert_array` | [Bindings](Pintrs/Bindings.lean) |  |  |
| `PyUnitRegistry::_convert_complex_array` | [Bindings](Pintrs/Bindings.lean) |  |  |
| `PyUnitRegistry::define` | [DefinitionAPI](Pintrs/DefinitionAPI.lean) |  |  |
| `PyUnitRegistry::get_compatible_units` | [Catalog](Pintrs/Catalog.lean) |  |  |
| `PyUnitRegistry::_is_non_multiplicative` | [Public](Pintrs/Public.lean) |  |  |
| `PyUnitRegistry::_is_log_unit` | [Public](Pintrs/Public.lean) |  |  |
| `PyUnitRegistry::_get_conversion_factor` | [Public](Pintrs/Public.lean) |  |  |
| `PyUnitRegistry::_get_root_units` | [Public](Pintrs/Public.lean) |  |  |
| `PyUnitRegistry::_get_dimensionality` | [DisplayAPI](Pintrs/DisplayAPI.lean), [Public](Pintrs/Public.lean) |  |  |
| `PyUnitRegistry::_format_units` | [Public](Pintrs/Public.lean) |  |  |
| `PyUnitRegistry::_get_prefixes` | [Catalog](Pintrs/Catalog.lean) |  |  |
| `PyUnitRegistry::get_base_units` | [Public](Pintrs/Public.lean) |  |  |
| `PyUnitRegistry::get_root_units` | [Public](Pintrs/Public.lean) |  |  |
| `PyUnitRegistry::get_dimensionality` | [DisplayAPI](Pintrs/DisplayAPI.lean), [Public](Pintrs/Public.lean) |  |  |
| `PyUnitRegistry::get_name` | [Catalog](Pintrs/Catalog.lean) |  |  |
| `PyUnitRegistry::get_symbol` | [Catalog](Pintrs/Catalog.lean) |  |  |
| `PyUnitRegistry::is_compatible_with` | [Public](Pintrs/Public.lean) |  |  |
| `PyUnitRegistry::parse_unit_name` | [Calls](Pintrs/Calls.lean), [NameParts](Pintrs/NameParts.lean) |  |  |
| `PyUnitRegistry::load_definitions` | [DefinitionAPI](Pintrs/DefinitionAPI.lean) |  |  |
| `PyUnitRegistry::default_format` | [Public](Pintrs/Public.lean) |  |  |
| `PyUnitRegistry::auto_reduce_dimensions` | [Public](Pintrs/Public.lean) |  |  |
| `PyUnitRegistry::__contains__` | [Catalog](Pintrs/Catalog.lean), [ExpressionAPI](Pintrs/ExpressionAPI.lean) |  |  |
| `PyUnitRegistry::__iter__` | [Calls](Pintrs/Calls.lean) |  |  |
| `PyUnitRegistry::__getattr__` | [Catalog](Pintrs/Catalog.lean) |  |  |
| `PyUnitRegistry::__reduce__` | [Objects](Pintrs/Objects.lean) |  |  |
| `PyUnitRegistry::__copy__` | [Catalog](Pintrs/Catalog.lean) |  |  |
| `PyUnitRegistry::__deepcopy__` | [Catalog](Pintrs/Catalog.lean) |  |  |
| `PyQuantity::Clone::clone` | [Objects](Pintrs/Objects.lean) |  |  |
| `PyQuantity::from_parts` | [Bindings](Pintrs/Bindings.lean) |  |  |
| `PyQuantity::rebuild` | [Bindings](Pintrs/Bindings.lean) |  |  |
| `PyQuantity::assign_from` | [Bindings](Pintrs/Bindings.lean) |  |  |
| `PyQuantity::dimensionless_value` | [Scalar](Pintrs/Scalar.lean) |  |  |
| `PyQuantity::require_dimensionless_factor` | [Scalar](Pintrs/Scalar.lean) |  |  |
| `PyQuantity::ensure_multiplicative` | [Scalar](Pintrs/Scalar.lean) |  |  |
| `PyQuantity::comparison_base` | [QuantityKeys](Pintrs/QuantityKeys.lean) |  |  |
| `PyQuantity::comparison_key` | [QuantityKeys](Pintrs/QuantityKeys.lean) |  |  |
| `PyQuantity::compare_ordered` | [QuantityKeys](Pintrs/QuantityKeys.lean) |  |  |
| `ensure_units_multiplicative` | [Scalar](Pintrs/Scalar.lean) |  |  |
| `registry_pyobject` | [Objects](Pintrs/Objects.lean) |  |  |
| `py_divmod` | [Division](Pintrs/Division.lean) |  |  |
| `floored_mod` | [Division](Pintrs/Division.lean) |  |  |
| `floored_div` | [Division](Pintrs/Division.lean) |  |  |
| `PyQuantity::new` | [Constructors](Pintrs/Constructors.lean) |  |  |
| `PyQuantity::magnitude` | [Scalar](Pintrs/Scalar.lean) |  |  |
| `PyQuantity::m` | [Scalar](Pintrs/Scalar.lean) |  |  |
| `PyQuantity::_registry` | [Objects](Pintrs/Objects.lean) |  |  |
| `PyQuantity::units` | [UnitAPI](Pintrs/UnitAPI.lean) |  |  |
| `PyQuantity::u` | [UnitAPI](Pintrs/UnitAPI.lean) |  |  |
| `PyQuantity::m_as` | [Bindings](Pintrs/Bindings.lean) |  |  |
| `PyQuantity::to` | [Bindings](Pintrs/Bindings.lean) |  |  |
| `PyQuantity::_to` | [Bindings](Pintrs/Bindings.lean) |  |  |
| `PyQuantity::ito` | [Bindings](Pintrs/Bindings.lean) |  |  |
| `PyQuantity::to_base_units` | [Bindings](Pintrs/Bindings.lean) |  |  |
| `PyQuantity::to_root_units` | [Bindings](Pintrs/Bindings.lean) |  |  |
| `PyQuantity::ito_base_units` | [Bindings](Pintrs/Bindings.lean) |  |  |
| `PyQuantity::ito_root_units` | [Bindings](Pintrs/Bindings.lean) |  |  |
| `PyQuantity::to_compact` | [Compact](Pintrs/Compact.lean) |  |  |
| `PyQuantity::to_reduced_units` | [Preferences](Pintrs/Preferences.lean) |  |  |
| `PyQuantity::ito_reduced_units` | [Preferences](Pintrs/Preferences.lean) |  |  |
| `PyQuantity::to_preferred` | [Preferences](Pintrs/Preferences.lean) |  |  |
| `PyQuantity::ito_preferred` | [Preferences](Pintrs/Preferences.lean) |  |  |
| `PyQuantity::to_unprefixed` | [Preferences](Pintrs/Preferences.lean) |  |  |
| `PyQuantity::ito_unprefixed` | [Preferences](Pintrs/Preferences.lean) |  |  |
| `PyQuantity::to_tuple` | [Constructors](Pintrs/Constructors.lean) |  |  |
| `PyQuantity::from_tuple` | [Constructors](Pintrs/Constructors.lean) |  |  |
| `PyQuantity::unit_items` | [Constructors](Pintrs/Constructors.lean) |  |  |
| `PyQuantity::compare` | [QuantityKeys](Pintrs/QuantityKeys.lean) |  |  |
| `PyQuantity::to_timedelta` | [Calls](Pintrs/Calls.lean) |  |  |
| `PyQuantity::plus_minus` | [Calls](Pintrs/Calls.lean) |  |  |
| `PyQuantity::dimensionality` | [Catalog](Pintrs/Catalog.lean) |  |  |
| `PyQuantity::dimensionless` | [Catalog](Pintrs/Catalog.lean) |  |  |
| `PyQuantity::unitless` | [Catalog](Pintrs/Catalog.lean) |  |  |
| `PyQuantity::check` | [Catalog](Pintrs/Catalog.lean) |  |  |
| `PyQuantity::is_compatible_with` | [UnitAPI](Pintrs/UnitAPI.lean) |  |  |
| `PyQuantity::compatible_units` | [Catalog](Pintrs/Catalog.lean) |  |  |
| `PyQuantity::_units_str` | [Catalog](Pintrs/Catalog.lean) |  |  |
| `PyQuantity::_units_dict` | [UnitAPI](Pintrs/UnitAPI.lean) |  |  |
| `PyQuantity::__repr__` | [DisplayAPI](Pintrs/DisplayAPI.lean) |  |  |
| `PyQuantity::__str__` | [DisplayAPI](Pintrs/DisplayAPI.lean) |  |  |
| `PyQuantity::__format__` | [DisplayAPI](Pintrs/DisplayAPI.lean) |  |  |
| `PyQuantity::__float__` | [Scalar](Pintrs/Scalar.lean) |  |  |
| `PyQuantity::__int__` | [Scalar](Pintrs/Scalar.lean) |  |  |
| `PyQuantity::__bool__` | [Scalar](Pintrs/Scalar.lean) |  |  |
| `PyQuantity::__neg__` | [Scalar](Pintrs/Scalar.lean) |  |  |
| `PyQuantity::__abs__` | [Scalar](Pintrs/Scalar.lean) |  |  |
| `PyQuantity::__round__` | [Scalar](Pintrs/Scalar.lean) |  |  |
| `PyQuantity::__add__` | [Addition](Pintrs/Addition.lean) |  |  |
| `PyQuantity::__radd__` | [Addition](Pintrs/Addition.lean) |  |  |
| `PyQuantity::__sub__` | [Addition](Pintrs/Addition.lean) |  |  |
| `PyQuantity::__rsub__` | [Addition](Pintrs/Addition.lean) |  |  |
| `PyQuantity::__mul__` | [Scalar](Pintrs/Scalar.lean) |  |  |
| `PyQuantity::__rmul__` | [Scalar](Pintrs/Scalar.lean) |  |  |
| `PyQuantity::__truediv__` | [Scalar](Pintrs/Scalar.lean) |  |  |
| `PyQuantity::__rtruediv__` | [Scalar](Pintrs/Scalar.lean) |  |  |
| `PyQuantity::__floordiv__` | [Division](Pintrs/Division.lean) |  |  |
| `PyQuantity::__rfloordiv__` | [Division](Pintrs/Division.lean) |  |  |
| `PyQuantity::__mod__` | [Division](Pintrs/Division.lean) |  |  |
| `PyQuantity::__rmod__` | [Division](Pintrs/Division.lean) |  |  |
| `PyQuantity::__divmod__` | [Division](Pintrs/Division.lean) |  |  |
| `PyQuantity::__rdivmod__` | [Division](Pintrs/Division.lean) |  |  |
| `PyQuantity::__pow__` | [Scalar](Pintrs/Scalar.lean) |  |  |
| `PyQuantity::__rpow__` | [Scalar](Pintrs/Scalar.lean) |  |  |
| `PyQuantity::__eq__` | [QuantityKeys](Pintrs/QuantityKeys.lean) |  |  |
| `PyQuantity::__ne__` | [QuantityKeys](Pintrs/QuantityKeys.lean) |  |  |
| `PyQuantity::__lt__` | [QuantityKeys](Pintrs/QuantityKeys.lean) |  |  |
| `PyQuantity::__le__` | [QuantityKeys](Pintrs/QuantityKeys.lean) |  |  |
| `PyQuantity::__gt__` | [QuantityKeys](Pintrs/QuantityKeys.lean) |  |  |
| `PyQuantity::__ge__` | [QuantityKeys](Pintrs/QuantityKeys.lean) |  |  |
| `PyQuantity::__hash__` | [QuantityKeys](Pintrs/QuantityKeys.lean) |  |  |
| `PyQuantity::__reduce__` | [Objects](Pintrs/Objects.lean) |  |  |
| `PyQuantity::__copy__` | [UnitAPI](Pintrs/UnitAPI.lean) |  |  |
| `PyQuantity::__deepcopy__` | [UnitAPI](Pintrs/UnitAPI.lean) |  |  |
| `PyUnit::Clone::clone` | [Objects](Pintrs/Objects.lean) |  |  |
| `PyUnit::propagated_registry` | [UnitProducts](Pintrs/UnitProducts.lean) |  |  |
| `PyUnit::ensure_multiplicative` | [UnitProducts](Pintrs/UnitProducts.lean) |  |  |
| `PyUnit::new` | [Constructors](Pintrs/Constructors.lean) |  |  |
| `PyUnit::_registry` | [Objects](Pintrs/Objects.lean) |  |  |
| `PyUnit::dimensionality` | [DisplayAPI](Pintrs/DisplayAPI.lean), [UnitAPI](Pintrs/UnitAPI.lean) |  |  |
| `PyUnit::dimensionless` | [UnitAPI](Pintrs/UnitAPI.lean) |  |  |
| `PyUnit::is_compatible_with` | [UnitAPI](Pintrs/UnitAPI.lean) |  |  |
| `PyUnit::compatible_units` | [Catalog](Pintrs/Catalog.lean) |  |  |
| `PyUnit::_units_str` | [UnitAPI](Pintrs/UnitAPI.lean) |  |  |
| `PyUnit::_units_dict` | [UnitAPI](Pintrs/UnitAPI.lean) |  |  |
| `PyUnit::__repr__` | [DisplayAPI](Pintrs/DisplayAPI.lean) |  |  |
| `PyUnit::__str__` | [DisplayAPI](Pintrs/DisplayAPI.lean) |  |  |
| `PyUnit::__format__` | [DisplayAPI](Pintrs/DisplayAPI.lean) |  |  |
| `PyUnit::__mul__` | [UnitProducts](Pintrs/UnitProducts.lean) |  |  |
| `PyUnit::__rmul__` | [UnitProducts](Pintrs/UnitProducts.lean) |  |  |
| `PyUnit::__truediv__` | [UnitAPI](Pintrs/UnitAPI.lean) |  |  |
| `PyUnit::__pow__` | [UnitAPI](Pintrs/UnitAPI.lean) |  |  |
| `PyUnit::__eq__` | [UnitAPI](Pintrs/UnitAPI.lean) |  |  |
| `PyUnit::__hash__` | [UnitAPI](Pintrs/UnitAPI.lean) |  |  |
| `PyUnit::__reduce__` | [Objects](Pintrs/Objects.lean) |  |  |
| `PyUnit::from_` | [UnitAPI](Pintrs/UnitAPI.lean) |  |  |
| `PyUnit::m_from` | [UnitAPI](Pintrs/UnitAPI.lean) |  |  |
| `PyUnit::systems` | [Objects](Pintrs/Objects.lean) |  |  |
| `PyUnit::compare` | [UnitAPI](Pintrs/UnitAPI.lean) |  |  |
| `PyUnit::__copy__` | [UnitAPI](Pintrs/UnitAPI.lean) |  |  |
| `PyUnit::__deepcopy__` | [UnitAPI](Pintrs/UnitAPI.lean) |  |  |
| `extract_units_string` | [Bridge](Pintrs/Bridge.lean) |  |  |
| `skip_sign` | [NumberText](Pintrs/NumberText.lean) |  |  |
| `skip_mantissa` | [NumberText](Pintrs/NumberText.lean) |  |  |
| `skip_exponent` | [NumberText](Pintrs/NumberText.lean) |  |  |
| `parse_quantity_string` | [NumberText](Pintrs/NumberText.lean) |  |  |
| `_core` | [ModuleAPI](Pintrs/ModuleAPI.lean) |  |  |

## [src/parser.rs](../src/parser.rs)

| Definition | Typed extraction | Outcome contract | Control flow |
|---|---|---|---|
| `parse_definitions` | [DefinitionFile](Pintrs/DefinitionFile.lean) |  |  |
| `strip_comment` | [Definitions](Pintrs/Definitions.lean) |  |  |
| `is_prefix_line` | [Definitions](Pintrs/Definitions.lean) |  |  |
| `parse_prefix` | [PrefixText](Pintrs/PrefixText.lean) |  |  |
| `parse_dimension` | [Definitions](Pintrs/Definitions.lean) |  |  |
| `parse_alias` | [Definitions](Pintrs/Definitions.lean) |  |  |
| `parse_unit` | [UnitText](Pintrs/UnitText.lean) |  |  |
| `eval_simple_expr` | [Definitions](Pintrs/Definitions.lean) |  |  |
| `eval_expression` | [Definitions](Pintrs/Definitions.lean) |  |  |
| `tokenize` | [Lexing](Pintrs/Lexing.lean) |  |  |
| `read_number` | [Lexing](Pintrs/Lexing.lean) |  |  |
| `eval_tokens` | [Definitions](Pintrs/Definitions.lean) |  |  |
| `eval_additive` | [Definitions](Pintrs/Definitions.lean) |  |  |
| `eval_multiplicative` | [Definitions](Pintrs/Definitions.lean) |  |  |
| `eval_power` | [Definitions](Pintrs/Definitions.lean) |  |  |
| `eval_atom` | [Definitions](Pintrs/Definitions.lean) |  |  |

## [src/registry.rs](../src/registry.rs)

| Definition | Typed extraction | Outcome contract | Control flow |
|---|---|---|---|
| `Scale::complex_root` | [Complex](Pintrs/Complex.lean) |  |  |
| `Conversion::apply` | [Conversion](Pintrs/Conversion.lean) |  |  |
| `Conversion::apply_complex` | [Complex](Pintrs/Complex.lean) |  |  |
| `UnitEntry::promote_gram` | [Kilogram](Pintrs/Kilogram.lean) |  |  |
| `UnitRegistry::new` | [Startup](Pintrs/Startup.lean) |  |  |
| `UnitRegistry::initialize` | [Startup](Pintrs/Startup.lean) |  |  |
| `UnitRegistry::resolve_all` | [DependencyPass](Pintrs/DependencyPass.lean) |  |  |
| `UnitRegistry::resolve_pass` | [DependencyPass](Pintrs/DependencyPass.lean) |  |  |
| `UnitRegistry::add_prefix` | [Registration](Pintrs/Registration.lean) |  |  |
| `UnitRegistry::try_add_unit` | [Loading](Pintrs/Loading.lean) |  |  |
| `UnitRegistry::promote_kilogram` | [Kilogram](Pintrs/Kilogram.lean) |  |  |
| `UnitRegistry::register_name` | [Registration](Pintrs/Registration.lean) |  |  |
| `UnitRegistry::register_unit` | [Registration](Pintrs/Registration.lean) |  |  |
| `UnitRegistry::resolve_relation` | [ExpressionCache](Pintrs/ExpressionCache.lean) |  |  |
| `UnitRegistry::eval_relation_tokens` | [Evaluation](Pintrs/Evaluation.lean) |  |  |
| `UnitRegistry::resolve_unit_ref` | [Resolution](Pintrs/Resolution.lean) |  |  |
| `UnitRegistry::rebuild_sorted_prefixes` | [Loading](Pintrs/Loading.lean) |  |  |
| `UnitRegistry::try_strip_prefix` | [Resolution](Pintrs/Resolution.lean) |  |  |
| `UnitRegistry::prefix_candidate` | [Resolution](Pintrs/Resolution.lean) |  |  |
| `UnitRegistry::get_canonical_name` | [Resolution](Pintrs/Resolution.lean) |  |  |
| `UnitRegistry::parse_unit_expr` | [ExpressionCache](Pintrs/ExpressionCache.lean) |  |  |
| `UnitRegistry::eval_unit_expr_tokens` | [Evaluation](Pintrs/Evaluation.lean) |  |  |
| `UnitRegistry::eval_unit_product` | [Evaluation](Pintrs/Evaluation.lean) |  |  |
| `UnitRegistry::resolve_to_canonical` | [Resolution](Pintrs/Resolution.lean) |  |  |
| `UnitRegistry::get_dimensionality` | [Dimensions](Pintrs/Dimensions.lean) |  |  |
| `UnitRegistry::ensure_unit_info_cached` | [Dimensions](Pintrs/Dimensions.lean) |  |  |
| `UnitRegistry::get_unit_dimensionality` | [Dimensions](Pintrs/Dimensions.lean) |  |  |
| `UnitRegistry::get_conversion_factor` | [Dimensions](Pintrs/Dimensions.lean) |  |  |
| `UnitRegistry::get_root_factor` | [Dimensions](Pintrs/Dimensions.lean) |  |  |
| `UnitRegistry::get_unit_factor` | [Dimensions](Pintrs/Dimensions.lean) |  |  |
| `UnitRegistry::get_root_units` | [Dimensions](Pintrs/Dimensions.lean) |  |  |
| `UnitRegistry::get_unit_root_units` | [Dimensions](Pintrs/Dimensions.lean) |  |  |
| `UnitRegistry::get_unit_offset` | [Resolution](Pintrs/Resolution.lean) |  |  |
| `UnitRegistry::is_offset_unit` | [Registry](Pintrs/Registry.lean) |  |  |
| `UnitRegistry::get_unit_log` | [Resolution](Pintrs/Resolution.lean) |  |  |
| `UnitRegistry::is_log_unit` | [Registry](Pintrs/Registry.lean) |  |  |
| `UnitRegistry::has_log_units` | [Registry](Pintrs/Registry.lean) |  |  |
| `UnitRegistry::is_non_multiplicative` | [Registry](Pintrs/Registry.lean) |  |  |
| `UnitRegistry::is_delta_unit` | [Addition](Pintrs/Addition.lean) |  |  |
| `UnitRegistry::delta_units_of` | [Addition](Pintrs/Addition.lean) |  |  |
| `UnitRegistry::offset_log_add_sub` | [Addition](Pintrs/Addition.lean) |  |  |
| `UnitRegistry::convert` | [Registry](Pintrs/Registry.lean) |  |  |
| `UnitRegistry::prepare_conversion` | [Registry](Pintrs/Registry.lean) |  |  |
| `UnitRegistry::reference_value` | [QuantityKeys](Pintrs/QuantityKeys.lean) |  |  |
| `UnitRegistry::conversion_scale` | [Registry](Pintrs/Registry.lean) |  |  |
| `UnitRegistry::has_offset_units` | [Registry](Pintrs/Registry.lean) |  |  |
| `UnitRegistry::is_known_unit` | [Resolution](Pintrs/Resolution.lean) |  |  |
| `UnitRegistry::define_unit` | [DefinitionAPI](Pintrs/DefinitionAPI.lean), [ExpressionCache](Pintrs/ExpressionCache.lean) |  |  |
| `UnitRegistry::define_prefix` | [DefinitionAPI](Pintrs/DefinitionAPI.lean), [ExpressionCache](Pintrs/ExpressionCache.lean) |  |  |
| `UnitRegistry::get_units_by_dimensionality` | [Catalog](Pintrs/Catalog.lean) |  |  |
| `UnitRegistry::get_all_prefixes` | [Catalog](Pintrs/Catalog.lean) |  |  |
| `UnitRegistry::get_all_unit_names` | [Catalog](Pintrs/Catalog.lean) |  |  |
| `UnitRegistry::parse_prefix_and_unit` | [NameParts](Pintrs/NameParts.lean) |  |  |
| `UnitRegistry::compact_candidate` | [PrefixSelection](Pintrs/PrefixSelection.lean) |  |  |
| `UnitRegistry::get_display_name` | [Catalog](Pintrs/Catalog.lean) |  |  |
| `UnitRegistry::format_units` | [Rendering](Pintrs/Rendering.lean) |  |  |
| `UnitRegistry::format_units_compact` | [Rendering](Pintrs/Rendering.lean) |  |  |
| `UnitRegistry::format_units_with` | [Rendering](Pintrs/Rendering.lean) |  |  |
| `si_scales` | [PrefixSelection](Pintrs/PrefixSelection.lean) |  |  |
| `checked_characters` | [Grouping](Pintrs/Grouping.lean) |  |  |
| `checked_tokens` | [UnitLexing](Pintrs/UnitLexing.lean) |  |  |
| `read_coefficient` | [UnitLexing](Pintrs/UnitLexing.lean) |  |  |
| `tokenize_relation` | [UnitLexing](Pintrs/UnitLexing.lean) |  |  |
| `power_after` | [Evaluation](Pintrs/Evaluation.lean) |  |  |
| `number_step` | [Evaluation](Pintrs/Evaluation.lean) |  |  |
| `closing_position` | [Evaluation](Pintrs/Evaluation.lean) |  |  |
| `is_rel_separator` | [UnitLexing](Pintrs/UnitLexing.lean) |  |  |
| `UnitRegistry::Default::default` | [Objects](Pintrs/Objects.lean) |  |  |

## [src/units_container.rs](../src/units_container.rs)

| Definition | Typed extraction | Outcome contract | Control flow |
|---|---|---|---|
| `display_power` | [Units](Pintrs/Units.lean) |  |  |
| `format_unit_power` | [Rendering](Pintrs/Rendering.lean) |  |  |
| `format_product` | [Rendering](Pintrs/Rendering.lean) |  |  |
| `UnitsContainer::format_with` | [Rendering](Pintrs/Rendering.lean) |  |  |
| `UnitsContainer::new` | [Containers](Pintrs/Containers.lean) |  |  |
| `UnitsContainer::from_map` | [Containers](Pintrs/Containers.lean) |  |  |
| `UnitsContainer::from_single` | [Containers](Pintrs/Containers.lean) |  |  |
| `UnitsContainer::is_empty` | [Containers](Pintrs/Containers.lean) |  |  |
| `UnitsContainer::get` | [Units](Pintrs/Units.lean) |  |  |
| `UnitsContainer::iter` | [Containers](Pintrs/Containers.lean) |  |  |
| `UnitsContainer::ordered` | [QuantityKeys](Pintrs/QuantityKeys.lean) |  |  |
| `UnitsContainer::single_name` | [Dimensions](Pintrs/Dimensions.lean) |  |  |
| `UnitsContainer::keys` | [Containers](Pintrs/Containers.lean) |  |  |
| `UnitsContainer::len` | [Containers](Pintrs/Containers.lean) |  |  |
| `UnitsContainer::contains` | [Containers](Pintrs/Containers.lean) |  |  |
| `UnitsContainer::add` | [Units](Pintrs/Units.lean) |  |  |
| `UnitsContainer::rename` | [Containers](Pintrs/Containers.lean) |  |  |
| `UnitsContainer::inner_map` | [Containers](Pintrs/Containers.lean) |  |  |
| `UnitsContainer::Default::default` | [Containers](Pintrs/Containers.lean) |  |  |
| `UnitsContainer::PartialEq::eq` | [Identity](Pintrs/Identity.lean) |  |  |
| `UnitsContainer::Hash::hash` | [Identity](Pintrs/Identity.lean) |  |  |
| `&UnitsContainer::Mul::mul` | [Units](Pintrs/Units.lean) |  |  |
| `&UnitsContainer::Div::div` | [Units](Pintrs/Units.lean) |  |  |
| `UnitsContainer::pow` | [Units](Pintrs/Units.lean) |  |  |
| `UnitsContainer::inv` | [Units](Pintrs/Units.lean) |  |  |
| `UnitsContainer::fmt::Display::fmt` | [Rendering](Pintrs/Rendering.lean) |  |  |
