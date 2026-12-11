from .graphs import GraphRegistry, GraphScenario, ScientificQuery, IdentificationReference

def default_registry(target='Diabetes_binary'):
    registry = GraphRegistry()
    I, N, U = ('IDENTIFIED', 'NON_IDENTIFIED', 'UNKNOWN')
    maps = {'Y': target, 'X': 'HighBP', 'W': 'HighChol', 'Z': 'HighBP'}

    def add(i, name, cat, edges, gen, emp='', target_node='Y', ref=(U, U, U), true=None, test=None, null=None, violated=()):
        graph = lambda e: 'dag { ' + e + ' }'
        registry.register(GraphScenario(f'G{i:02}', name, f'C{cat:02}', graph(edges), gen, ScientificQuery((target_node,)), IdentificationReference(*ref), graph(true) if true else None, tuple(((v, maps[v]) for v in emp)), test, null, violated))
    add(1, 'Single-variable MCAR', 1, 'Y; R_Y', 'mcar', 'Y', ref=(I, I, I))
    add(2, 'Multivariable MCAR', 1, 'X -> Y; R_X; R_Y', 'multivariable_mcar', 'XY', ref=(I, I, I))
    add(3, 'MAR with one driver', 2, 'X -> Y; X -> R_Y', 'mar_single', 'XY', ref=(I, I, I))
    add(4, 'MAR with multiple drivers', 2, 'W -> X; W -> Y; X -> Y; W -> R_Y; X -> R_Y', 'mar_multiple', 'WXY', ref=(I, I, I))
    add(5, 'Partially observed driver', 3, 'X -> Y; X -> R_Y; R_X', 'sequential_mnar', 'XY', ref=(I, I, I))
    seq = 'W -> X; W -> Y; X -> Y; W -> R_X; X -> R_Y'
    add(6, 'Three-variable sequential MNAR', 3, seq, 'sequential_three', 'WXY', ref=(I, I, I))
    add(7, 'Cross-missingness', 3, 'X -> Y; X -> R_Y; Y -> R_X', 'cross_missingness', 'XY', ref=(I, I, I))
    add(8, 'Cross-missingness with covariate', 3, 'W -> X; W -> Y; X -> Y; X -> R_Y; Y -> R_X', 'cross_with_covariate', 'WXY', ref=(I, I, I))
    coll = 'X -> Y; X -> R_Y; R_X -> R_Y'
    add(9, 'Indicator dependence', 4, coll, 'indicator_dependency', 'XY', ref=(I, I, N))
    add(10, 'Intervention recovery', 4, 'X -> R_Y; R_Y -> R_Z; R_Z -> R_X; R_Y <-> R_X; Y; Z', 'intervention', target_node='X')
    add(11, 'Simple fixing', 4, 'X1 -> X2; X2 -> R_X1; R_X1 -> R_X2', 'fixing_simple', target_node='X1')
    add(12, 'Partial-order fixing', 4, 'X1 -> X2; X1 -> R_X2; X2 -> R_X3; X3 -> R_X1; R_X3 -> R_X2', 'fixing_partial_order', target_node='X1')
    add(13, 'Set fixing', 4, 'X2 -> X3; X1 -> R_X2; X2 -> R_X1; X2 -> R_X3; X3 -> R_X2; R_X1 -> R_X2; R_X1 -> R_X3', 'fixing_set', target_node='X1')
    add(14, 'Four-variable fixing', 4, 'X1 -> X3; X3 -> X2; X1 -> R_X2; X1 -> R_X4; X2 -> R_X1; X4 -> R_X1; X4 -> R_X3; R_X2 -> R_X1; R_X2 -> R_X3; R_X3 -> R_X1; R_X4 -> R_X2', 'fixing_four', target_node='X1')
    add(15, 'Marginal but not full law', 5, 'Y -> X; X <-> R_Y', 'target_specific_latent', ref=(I, N, N))
    add(16, 'Other variable self-masked', 5, 'Y -> X; X -> R_X; R_Y', 'target_specific_selfmask', 'XY', ref=(I, N, N))
    add(17, 'Block sequential', 5, 'X1 -> X2; X2 -> X3; X1 -> X3; X1 -> R_X2; X1 -> R_X3; X2 -> R_X3; R_X1 -> R_X2; R_X2 -> R_X3; R_X1 -> R_X3', 'block_sequential', target_node='X1')
    add(18, 'Ordered helpers', 5, 'X1 -> X2; X2 -> X3; X3 -> X4; X1 -> R_X4; X2 -> R_X3; X3 -> R_X2; X4 -> R_X2; X1 <-> X2; R_X3 <-> R_X2', 'ordered_helpers', target_node='X4')
    add(19, 'Self-masking', 6, 'Y -> R_Y', 'self_masking', 'Y', ref=(N, N, N))
    add(20, 'Latent outcome-indicator cause', 6, 'Y <-> R_Y', 'latent_common_cause', ref=(N, N, N))
    add(21, 'Colluder duplicate', 6, coll, 'colluder', 'XY', ref=(I, I, N))
    add(22, 'Colluding path', 6, 'X1 -> X2; X2 -> X3; X3 -> R_X1; X1 -> R_X2; X1 -> R_X3; R_X3 -> R_X2; R_X2 -> R_X1; X2 -> R_X3; X1 <-> X3; X2 <-> R_X3; R_X1 <-> R_X3', 'colluding_path', target_node='X1')
    add(23, 'Dependent self-masking', 6, 'X -> Y; Y -> R_X; Y -> R_Y', 'dependent_selfmask', 'XY', ref=(N, N, N))
    shadow = 'Y -> Z; Y -> R_Y'
    for i, name, gen, emp in [(24, 'Empirical shadow', 'shadow_empirical', 'YZ'), (25, 'Strong shadow', 'shadow_strong', ''), (26, 'Weak shadow', 'shadow_weak', ''), (27, 'Exact rank deficiency', 'shadow_rank_deficient', '')]:
        add(i, name, 7, shadow, gen, emp, ref=(N, N, N), violated=('A11',) if i == 27 else ())
    add(28, 'Overidentified shadow', 7, 'Y -> Z1; Y -> Z2; Y -> R_Y', 'shadow_overidentified', ref=(N, N, N))
    add(29, 'Incorrect MAR', 8, 'X -> Y; X -> R_Y', 'wrong_mar', 'XY', ref=(I, I, I), true='X -> Y; X -> R_Y; Y -> R_Y', violated=('A03', 'A05'))
    add(30, 'Omitted driver', 8, 'W -> X; W -> Y; X -> Y; X -> R_Y', 'omitted_driver', 'WXY', ref=(I, I, I), true='W -> X; W -> Y; X -> Y; X -> R_Y; W -> R_Y', violated=('A03',))
    add(31, 'Invalid shadow', 8, shadow, 'shadow_invalid', ref=(N, N, N), true=shadow + '; Z -> R_Y', violated=('A03', 'A10'))
    add(32, 'Incorrect MCAR', 8, 'X -> Y; R_Y', 'wrong_mcar', 'XY', ref=(I, I, I), true='X -> Y; X -> R_Y', violated=('A03', 'A04'))
    st = 'Z -> X; Z -> Y; X -> R_Z; Y -> R_Z; R_X'
    add(33, 'Self-masking null', 9, st, 'self_detection_null', target_node='X', test='self_masking', null=True)
    add(34, 'Self-masking alternative', 9, st, 'self_detection_alternative', target_node='X', true=st + '; X -> R_X', test='self_masking', null=False)
    v = 'X1 -> X3; X2 -> X3; X3 -> R_X2; R_X2 -> R_X1; R_X3'
    add(35, 'Verma null', 9, v, 'verma_null', target_node='X3', test='verma', null=True)
    add(36, 'Verma alternative', 9, v, 'verma_alternative', target_node='X3', true=v + '; X1 -> X2', test='verma', null=False)
    add(37, 'CI null', 9, seq, 'conditional_independence_null', 'WXY', test='conditional_independence', null=True)
    add(38, 'CI alternative', 9, 'W -> X; W -> Y; X -> Y; R_X; R_Y', 'conditional_independence_alternative', 'WXY', true=seq, test='conditional_independence', null=False)
    return registry
