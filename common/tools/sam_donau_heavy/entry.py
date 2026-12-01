#!/usr/bin/env python3
import sys
from tools.sam_donau_heavy.driver import main
if __name__ == '__main__':
    try:
        sys.exit(main())
    except Exception as error:
        print('Heavy54: '+str(error),file=sys.stderr)
        sys.exit(1)
