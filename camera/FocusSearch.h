/*
 * SPDX-FileCopyrightText: 2026 SpinStudios77
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <math.h>
#include <stdint.h>
#include <stdlib.h>

/*
 * Continuous autofocus by contrast: finds the lens position with the sharpest picture and stays there until the scene
 * changes. It gets the camera chip's sharpness values of each picture and answers with the next lens position.
 *
 * It never leaves a good place without need: a new search first looks a few steps to both sides (PROBE), and only
 * follows the sharpness (CLIMB) if one side is better. The whole range is only searched (SWEEP) when the camera
 * starts and where nearby positions look alike, that is where the lens is far off or there is nothing to focus on.
 */
class FocusSearch {
public:
    /* The sharpness values: rows x columns over the picture. */
    static const int COLUMNS = 18, ROWS = 14;
    /* Answer of picture(): leave the lens where it is. */
    static const int KEEP = -1;
    /* What status() returns, the numbers the camera program expects. */
    enum Status { CHANGED = 1, SEARCHING = 2, FOCUSED = 3, SEARCHING_ONCE = 32, FOUND_ONCE = 48, FAILED_ONCE = 64 };
    /* What it is doing. */
    enum Phase { WAIT, SWEEP, PROBE, CLIMB, SETTLE, WATCH };

    /*
     * Brief: say how far the lens can go.
     * Params: far/near - lens positions for infinity and for the closest distance.
     * Returns: nothing.
     */
    void range(int far, int near) {
        mLow = far - BEYOND_FAR;
        mHigh = near + BEYOND_NEAR;
        mFar = far;
    }

    /*
     * Brief: start over.
     * Params: far/near - see range(); lens - where it is now; sweep -
     *         true to search the whole range first; once - true to focus only once and quickly, like after a tap,
     *         false to follow the scene.
     * Returns: nothing.
     */
    void start(int far, int near, int lens, bool sweep, bool once = false) {
        range(far, near);
        mLens = lens;
        for (int &h : mHistory)
            h = lens;
        mPictures = 0;
        mReference = 0;
        mNeedSweep = sweep;
        mOnce = once;
        wait();
    }

    /*
     * Brief: take in one picture.
     * Params: grid - its COLUMNS x ROWS sharpness values; seconds - time since the last picture.
     * Returns: where the lens should go, or KEEP.
     */
    int picture(const uint32_t *grid, float seconds) {
        const float f = measure(grid);
        const int before = mLens;
        if (seconds > 0.005f && seconds < 0.5f)
            mInterval += (seconds - mInterval) / 4;
        mSlow = mInterval > 0.045f;
        /* This picture was taken with the lens where it was told to go DELAY pictures ago. If there are few
         * pictures per second, half of it was taken when it had moved on already. */
        int at = mHistory[(mPictures + HISTORY - DELAY) % HISTORY];
        if (mSlow)
            at = (at + mHistory[(mPictures + HISTORY - DELAY + 1) % HISTORY] + 1) / 2;
        mPictures++;
        mInPhase++;
        switch (mPhase) {
        case WAIT: onWait(f); break;
        case SWEEP: onSweep(f, at); break;
        case PROBE: onProbe(f, at); break;
        case CLIMB: onClimb(f, at); break;
        case SETTLE: onSettle(f, at); break;
        case WATCH: onWatch(f); break;
        }
        mLast = f;
        mPast[mPictures % HISTORY] = f;
        for (int i = 0; i < CELLS; i++)
            mLastShape[i] = mShape[i];
        mHistory[(mPictures + HISTORY - 1) % HISTORY] = mLens;
        return mLens == before ? KEEP : mLens;
    }

    /* Returns the state for the camera program. */
    Status status() const {
        const bool there = mPhase == WATCH || mPhase == SETTLE;
        if (mOnce)
            return !there ? SEARCHING_ONCE : mFound ? FOUND_ONCE : FAILED_ONCE;
        return there ? FOCUSED : mPhase == WAIT ? CHANGED : SEARCHING;
    }
    /* Returns the current phase, the lens position, the last sharpness, how often everything was searched. */
    Phase phase() const { return mPhase; }
    int lens() const { return mLens; }
    float sharpness() const { return mLast; }
    int sweeps() const { return mSweeps; }

private:
    static const int HISTORY = 8;
    static const int DELAY = 2;             /* pictures until a new lens position shows */
    static const int CALM = 5;              /* wait at least that many pictures */
    static const int CELLS = COLUMNS * ROWS;
    /* Search range: a little beyond the factory's values, as they depend on temperature and on how the phone is held. */
    static const int BEYOND_FAR = 40, BEYOND_NEAR = 20;
    /* The sharpness falls to 60 % this many lens steps from the peak (depth of field of the lens). */
    static constexpr float PEAK_WIDTH = 19;
    static const int SWEEP_STEP = 20, SWEEP_STEP_SLOW = 26;     /* slow: few pictures per second */
    static const int PROBE_STEP = 10;        /* how far a probe looks to both sides */
    static const int CLIMB_LEAST = 4, CLIMB_MOST = 14;
    static constexpr float SAME = 0.02f;    /* sharpness values that differ by less are the same */
    static constexpr float PLAIN = 1.06f;   /* at a peak or on its slope, PROBE_STEP makes more difference than that */
    static constexpr float NOTHING = 2e4f;  /* less sharpness than that is only noise: something black, a covered lens */
    static constexpr float BEND = 0.015f;   /* three values that bend more than that make a peak */
    static constexpr float RECHECK_SECONDS = 1.2f;  /* after a search, small changes have to wait that long */
    static const int ROUNDS = 3;            /* probe and climb at most that often */
    static const int SAMPLES = 64;

    /*
     * Brief: how sharp a picture is: the middle counts most.
     * Params: grid - sharpness values. Also fills mShape, the share of each cell.
     * Returns: the sharpness.
     */
    float measure(const uint32_t *grid) {
        float sum = 0, all = 0;
        for (int y = 0; y < ROWS; y++)
            for (int x = 0; x < COLUMNS; x++) {
                const float v = (float)grid[y * COLUMNS + x];
                const bool middle = x >= 6 && x < 12 && y >= 5 && y < 9, around = x >= 3 && x < 15 && y >= 3 && y < 11;
                sum += v * (middle ? 4 : around ? 1 : 0);
                all += v;
                mShape[y * COLUMNS + x] = v;
            }
        for (float &s : mShape)
            s /= all + 1;
        return sum + 1;
    }

    /*
     * Brief: how differently the sharpness is spread over two pictures, whatever their brightness.
     * Params: a/b - shares of the cells.
     * Returns: 0 (same) to 2.
     */
    static float distance(const float *a, const float *b) {
        float d = 0;
        for (int i = 0; i < CELLS; i++)
            d += fabsf(a[i] - b[i]);
        return d;
    }

    /* Brief: sharpness of an earlier picture. Params: n - how many before the last one. Returns: the sharpness. */
    float past(int n) const { return mPast[(mPictures - 1 - n + HISTORY) % HISTORY]; }

    /* Brief: move the lens. Params: p - position, gets limited to the range. Returns: nothing. */
    void go(float p) { mLens = (int)lroundf(p < mLow ? mLow : p > mHigh ? mHigh : p); }

    /* Brief: begin a phase. Params: p - which. Returns: nothing. */
    void enter(Phase p) {
        mPhase = p;
        mInPhase = 0;
        mCalm = 0;
    }

    /* Brief: wait for a calm picture, then search. Params: none. Returns: nothing. */
    void wait() {
        enter(WAIT);
        mRound = 0;
        mSwept = false;
    }

    /* Brief: forget the samples of the last search. Params: none. Returns: nothing. */
    void clear() { mCount = 0; }

    /*
     * Brief: remember how sharp the picture was at a position; later values replace earlier ones.
     * Params: p - position; f - sharpness.
     * Returns: nothing.
     */
    void add(int p, float f) {
        for (int i = 0; i < mCount; i++)
            if (mAt[i] == p) {
                mValue[i] = f;
                return;
            }
        if (mCount < SAMPLES) {
            mAt[mCount] = p;
            mValue[mCount++] = f;
        }
    }

    /*
     * Brief: the peak of the samples: a parabola through the logarithms of the best one and its neighbours.
     * Params: best - receives the highest sharpness; least - the lowest one.
     * Returns: lens position.
     */
    float peak(float *best, float *least) const {
        int b = 0;
        *least = mValue[0];
        for (int i = 1; i < mCount; i++) {
            if (mValue[i] > mValue[b])
                b = i;
            *least = fminf(*least, mValue[i]);
        }
        *best = mValue[b];
        int l = -1, r = -1;
        for (int i = 0; i < mCount; i++) {
            if (mAt[i] < mAt[b] && (l < 0 || mAt[i] > mAt[l]))
                l = i;
            if (mAt[i] > mAt[b] && (r < 0 || mAt[i] < mAt[r]))
                r = i;
        }
        if (l < 0 || r < 0)
            return (float)mAt[b];
        const float x1 = (float)(mAt[l] - mAt[b]), x2 = (float)(mAt[r] - mAt[b]);
        const float y1 = logf(mValue[l] / mValue[b]), y2 = logf(mValue[r] / mValue[b]);
        /* y = p x^2 + q x through (0,0), (x1,y1), (x2,y2) */
        const float d = x1 * x2 * (x1 - x2);
        const float p = (x2 * y1 - x1 * y2) / d, q = (x1 * x1 * y2 - x2 * x2 * y1) / d;
        if (p >= 0)
            return (float)mAt[b];
        const float x = -q / (2 * p);
        return mAt[b] + fmaxf(x1 / 2, fminf(x2 / 2, x));
    }

    /* Brief: search the whole range, from the far end. Params: none. Returns: nothing. */
    void sweep() {
        enter(SWEEP);
        clear();
        mSwept = true;
        mNeedSweep = false;
        mSweeps++;
        mBefore = mLens;
        mStep = mSlow ? SWEEP_STEP_SLOW : SWEEP_STEP;
        go(mLow);
    }

    /*
     * Brief: look to both sides of a place.
     * Params: p - the place; f - sharpness there if known, else 0.
     * Returns: nothing.
     */
    void probe(float p, float f) {
        enter(PROBE);
        clear();
        go(p);
        mBase = mLens;
        mSide = 0;
        mSum = 0;
        mSeen = 0;
        if (f > 0) {
            add(mBase, f);
            mSide = 1;
            go(mBase + PROBE_STEP);
        }
    }

    /* Brief: go to a place and stay. Params: p - position; found - it is sharp there. Returns: nothing. */
    void settle(float p, bool found = true) {
        enter(SETTLE);
        mFound = found;
        go(p);
        mSum = 0;
        mSeen = 0;
    }

    /* Brief: wait until the picture is calm. Params: f - sharpness. Returns: nothing. */
    void onWait(float f) {
        /* The brightness settles over many pictures: compare the last three (this one isn't in mPast yet) with the
         * three before. A sweep only looks for the rough place, it can start earlier. */
        const float now = mSlow ? f + past(0) : f + past(0) + past(1);
        const float then = mSlow ? past(1) + past(2) : past(2) + past(3) + past(4);
        const bool calm = mInPhase > (mSlow ? CALM - 2 : CALM) && fabsf(now / then - 1) < (mNeedSweep ? 0.12f : 0.035f) &&
                          distance(mShape, mLastShape) < 0.12f;
        mCalm = calm ? mCalm + 1 : 0;
        if (mCalm < 2 && mInPhase < (mOnce ? 4 : 30))
            return;
        if (f < NOTHING) {
            settle(mNeedSweep ? mFar + 12 : mLens, false);
            return;
        }
        if (mNeedSweep)
            sweep();
        else
            probe((float)mLens, (f + mLast) / 2);
    }

    /* Brief: next step of a sweep. Params: f - sharpness; at - lens position of that picture. Returns: nothing. */
    void onSweep(float f, int at) {
        if (mInPhase <= DELAY) {    /* the pictures before the lens arrived */
            if (mInPhase == DELAY)
                go(mLens + mStep);
            return;
        }
        add(at, f);
        float best, least;
        const float p = peak(&best, &least);
        const bool passed = f < 0.7f * best && at > p + 1.5f * mStep;
        if (at < mHigh && !passed) {
            go(mLens + mStep);
            return;
        }
        /* A real peak stands out from everything that isn't near it. */
        float far = 0;
        int count = 0;
        for (int i = 0; i < mCount; i++)
            if (fabsf(mAt[i] - p) > 2 * PEAK_WIDTH) {
                far += mValue[i];
                count++;
            }
        /* After a tap the lens is usually right already, and the brightness changes with the search. */
        if (best < (mOnce ? 1.2f : 1.1f) * least || (count && far / count > (mOnce ? 0.88f : 0.92f) * best)) {
            /* Nothing to focus on. */
            settle(mReference > 0 || mOnce ? mBefore : mFar + 12, false);
            return;
        }
        probe(p, 0);
    }

    /* Brief: next step of a probe. Params: f - sharpness; at - lens position of that picture. Returns: nothing. */
    void onProbe(float f, int at) {
        if (mInPhase <= DELAY || at != mLens)
            return;
        mSum += f;
        if (++mSeen < (mSlow || mOnce ? 1 : 2))
            return;
        add(at, mSum / mSeen);
        mSum = 0;
        mSeen = 0;
        mInPhase = 0;
        if (++mSide < 3) {
            /* First up, then down. */
            go(mSide == 1 ? mBase + PROBE_STEP : mBase - PROBE_STEP);
            if (mLens != at)
                return;
        }
        float here = 0, up = 0, down = 0;
        for (int i = 0; i < mCount; i++) {
            if (mAt[i] == mBase)
                here = mValue[i];
            else if (mAt[i] > mBase)
                up = mValue[i];
            else
                down = mValue[i];
        }
        mRound++;
        float best, least;
        float p = peak(&best, &least);
        const float side = fmaxf(up, down);
        /* If the three values bend like a peak does, it can be calculated even if it is a little beside them. */
        const float bend = up > 0 && down > 0 ? 2 * logf(here) - logf(up) - logf(down) : 0;
        const float beside = bend > BEND ? PROBE_STEP / 2.0f * logf(up / down) / bend : 1000;
        if (fabsf(beside) < 1.3f * PROBE_STEP)
            p = mBase + beside;
        const bool peaked = here >= side * (1 - SAME) || fabsf(beside) < 1.3f * PROBE_STEP;
        if (!mSwept && (best < least * PLAIN || (mOnce && !peaked))) {
            /* Everything looks alike: the peak is far away, or there is nothing to see. After a tap sweeping is
             * quicker than climbing. */
            sweep();
            return;
        }
        if (peaked || mRound >= ROUNDS || mOnce) {
            if (!peaked && bend > BEND)     /* once: no second look, a good guess has to do */
                p = mBase + (up > down ? 1.4f : -1.4f) * PROBE_STEP;
            settle(p);
            return;
        }
        enter(CLIMB);
        mWay = up > down ? 1 : -1;
        go(mBase + mWay * (PROBE_STEP + CLIMB_MOST / 2));
    }

    /* Brief: next step of a climb. Params: f - sharpness; at - lens position of that picture. Returns: nothing. */
    void onClimb(float f, int at) {
        if (mInPhase <= DELAY)
            return;
        add(at, f);
        float best, least;
        const float p = peak(&best, &least);
        const float past = (at - p) * mWay;
        mCalm = f < 0.97f * best ? mCalm + 1 : 0;
        const bool end = at == (mWay > 0 ? mHigh : mLow);
        if (end || (past > 0 && (f < 0.88f * best || mCalm >= 2))) {
            probe(p, 0);
            return;
        }
        /* The steeper it gets sharper, the farther the peak is. */
        int from = 0;
        for (int i = 1; i < mCount; i++)
            if (mAt[i] != at && abs(mAt[i] - at) < abs(mAt[from] - at))
                from = i;
        const float way = (float)(at - mAt[from]) * mWay;
        const float slope = way > 0 ? logf(f / mValue[from]) / way : 0;
        const float left = slope * PEAK_WIDTH * PEAK_WIDTH - (mLens - at) * mWay;
        float step = left / 2;
        if (best < 1.2f * least)
            step = CLIMB_MOST;      /* still in the plain */
        go(mLens + mWay * fmaxf(CLIMB_LEAST, fminf(CLIMB_MOST, step)));
    }

    /* Brief: arrived: remember how it looks here. Params: f - sharpness; at - lens position. Returns: nothing. */
    void onSettle(float f, int at) {
        if (mInPhase <= DELAY + 1 || at != mLens)
            return;
        mSum += f;
        if (++mSeen < 3)
            return;
        mReference = mSum / mSeen;
        for (int i = 0; i < CELLS; i++)
            mReferenceShape[i] = mShape[i];
        enter(WATCH);
        mMoved = 0;
        mResting = 0;
    }

    /* Brief: stay until the scene has changed for a few pictures. Params: f - sharpness. Returns: nothing. */
    void onWatch(float f) {
        const float r = f / mReference;
        if (mOnce || f < NOTHING)
            return;
        const float d = distance(mShape, mReferenceShape);
        const bool changed = r < 0.75f || r > 1.33f || d > 0.45f;
        mCalm = changed ? mCalm + 1 : 0;
        /*
         * A little closer or farther only makes the picture a little blurry. So look again whenever something has
         * changed a bit and the picture has come to rest, but not all the time.
         */
        mMoved = r < 0.95f || r > 1.06f || d > 0.15f ? mMoved + 1 : 0;
        const bool rest = fabsf(f / mLast - 1) < 0.03f && distance(mShape, mLastShape) < 0.1f;
        mResting = rest ? mResting + 1 : 0;
        if (mMoved >= 6 && mResting >= 5 && mInPhase * mInterval > RECHECK_SECONDS) {
            wait();
            return;
        }
        if (mCalm >= 5 || (mCalm >= 2 && d > 0.9f))     /* at once if it's another place, like one that was tapped */
            wait();
    }

    int mLow = 0, mHigh = 0, mFar = 0, mLens = 0;
    int mHistory[HISTORY] = {};             /* lens position after each of the last pictures */
    int mPictures = 0, mInPhase = 0;
    float mInterval = 0.033f;               /* seconds between two pictures */
    bool mSlow = false;                     /* few pictures per second */
    int mStep = SWEEP_STEP;
    Phase mPhase = WAIT;
    bool mNeedSweep = false, mSwept = false, mOnce = false, mFound = false;
    int mSweeps = 0, mRound = 0, mBefore = 0;
    int mCalm = 0;                          /* pictures in a row: calm, changed or worse, depending on the phase */
    int mMoved = 0, mResting = 0;           /* watching: pictures in a row that differ a bit from the first, or are calm */
    float mLast = 1, mReference = 0;
    float mPast[HISTORY] = {};              /* sharpness of the last pictures */
    float mShape[CELLS] = {}, mLastShape[CELLS] = {}, mReferenceShape[CELLS] = {};
    int mAt[SAMPLES] = {};                  /* samples: lens position and sharpness */
    float mValue[SAMPLES] = {};
    int mCount = 0;
    int mBase = 0, mSide = 0, mSeen = 0, mWay = 1;
    float mSum = 0;
};
