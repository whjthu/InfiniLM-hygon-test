    if PAIR_ARM == "resume10":
        match_path=work/'pci-match.json'
        match_raw=exact(match_path,16384) if match_path.exists() else None
        if match_raw is not None:
            match=json.loads(match_raw)
            state=validate_affinity(established,established['boot_id_SHA256'],established['PCIs'])
            identity(match,expected)
            need(match['pretraining'] is True and match['actual_step']==established['actual_step']
                 and match['expected_PCI']==state['physical_PCI']
                 and match['boot_id_SHA256']==state['boot_id_SHA256']
                 and match['first_independent_terminal_SHA256']==state['first_independent_terminal_SHA256'],
                 'EXACT_SAME_PCI_WITNESS_BOUND_TO_CURRENT_TERMINAL')
            status=match['status']
            need(status in ('matched','wrong_pci','provider_unverified'), 'EXACT_BOUNDED_PRETRAINING_PCI_RESULT')
            if status=='matched':
                need(match['actual_PCI']==state['physical_PCI'] and
                     (worker is None or worker.get('physical_PCI') in (None,match['actual_PCI'])),
                     'EXACT_PRETRAINING_AND_NATIVE_PCI')
            else:
                need(worker is None and verdict['actual_GPU_step'][2:4]!=['COMPLETED','0:0']
                     and ((status=='wrong_pci' and match['actual_PCI'] in state['PCIs'] and
                           match['actual_PCI']!=state['physical_PCI']) or
                          (status=='provider_unverified' and match['actual_PCI'] is None)),
                     'EXACT_PRETRAINING_REJECT_WITH_NO_WORKER')
                verdict.update(completed_updates=0,missing_updates=15,passed=False)
            verdict.update(PRETRAINING_PCI_SHA256=pin(match_raw)['SHA256'],PRETRAINING_PCI_status=status)
        else:
            need(worker is None, 'MISSING_PRETRAINING_SAME_PCI_WITNESS')
            verdict.update(PRETRAINING_PCI_SHA256=None,PRETRAINING_PCI_status='unknown',passed=False)
